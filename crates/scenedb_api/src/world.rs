#![allow(unused_imports)]
use crate::archetype::Archetype;
use crate::archetype::ArchetypeId;
use crate::archetype::ArchetypeKey;
use crate::component::Column;
use crate::component::Component;
use crate::component::ComponentId;
use crate::component::ErasedColumn;
use crate::entity::Entity;
use crate::entity::EntitySlot;
use crate::replication::ChangeTracker;
use ahash::AHashMap;
use std::mem::MaybeUninit;
use std::any::Any;
pub use crate::mut_guard::Mut;
pub use crate::mut_guard::MutDyn;
use crate::mut_guard::HookSources;
use crate::mut_guard::MutHooks;

/// The central ECS store: owns all entities, their component data, and the
/// archetype graph.
///
/// # Entity lifecycle
///
/// 1. [`World::spawn`] allocates a slot and places the entity in the empty
///    archetype (no components).
/// 2. [`World::insert`] adds a component, migrating the entity to a new
///    archetype.
/// 3. [`World::remove`] strips a component, migrating back.
/// 4. [`World::despawn`] frees the slot and swap-removes the entity from its
///    archetype.
///
/// # Queries
///
/// Use [`World::query`] to iterate entities matching a component pattern.
/// Queries scan all archetypes, using the `u64` bitmask to skip non-matching
/// archetypes in constant time.
pub struct World {
    pub entity_slots: Vec<EntitySlot>,
    pub free_slots: Vec<u32>,
    pub archetypes: Vec<Archetype>,
    pub archetype_index: AHashMap<ArchetypeKey, ArchetypeId>,
    /// GPU-mirror wiring for `#[gpu]`-tagged component fields (see
    /// `crate::gpu::world_mirror`). `None` (the default) means `insert`
    /// behaves exactly as it does without the `gpu` feature at all — this
    /// field, and the one check against it in `insert_inner`, are the
    /// entire surface area this crate's GPU layer adds to `World` itself.
    /// Compiled out completely without the `gpu` feature (CONTRACTS C0:
    /// `--no-default-features` never depends on `wgpu`).
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub gpu_mirror: Option<crate::gpu::GpuMirrorHandle>,
    /// Change-tracking wiring, attached the same way as `gpu_mirror` above
    /// (see [`Self::attach_change_tracker`]). `None` (the default) means
    /// `spawn`/`insert`/`remove`/`despawn`/`get_mut` behave exactly as they
    /// always have -- no tracking, no cost beyond the `Option::is_none()`
    /// check. Once attached, every one of those calls records into it
    /// automatically -- no `_tracked`-suffixed call needed anywhere. Not
    /// `gpu`-feature-gated: replication is always available (CONTRACTS C0).
    #[doc(hidden)] pub change_tracker: Option<crate::replication::SharedChangeTracker>,
    /// Optional external inspector sink. The callback receives a complete snapshot
    /// after authoritative SceneDB mutations and GPU mirror flushes.
    #[cfg(feature = "telemetry")]
    #[allow(clippy::type_complexity, reason = "a boxed callback, named by its field")]
    #[doc(hidden)] pub inspector_callback: Option<Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>>,
    #[cfg(feature = "telemetry")]
    #[allow(clippy::type_complexity, reason = "a boxed callback, named by its field")]
    #[doc(hidden)] pub inspector_metadata_callback: Option<Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>>,
    #[cfg(feature = "telemetry")]
    #[doc(hidden)] pub inspector_last_publish: std::sync::Mutex<Option<std::time::Instant>>,
    #[cfg(feature = "telemetry")]
    #[doc(hidden)] pub inspector_request_queue: Option<std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<Vec<u8>>>>>,
    #[cfg(feature = "telemetry")]
    #[doc(hidden)] pub inspector_response_callback: Option<std::sync::Arc<dyn Fn(Vec<u8>) + Send + Sync>>,
    /// Object subscriptions (see [`crate::object_subscriptions`]): views
    /// following one object's writes. `None` until the first subscription,
    /// so an unwatched world pays one `Option` check per write.
    #[doc(hidden)] pub object_subscriptions: Option<crate::object_subscriptions::ObjectSubscriptionsHandle>,
    /// Maps an entity to the object its components belong to, for object
    /// subscriptions ([`Self::set_object_resolver`]).
    #[doc(hidden)] pub object_resolver: crate::object_subscriptions::ObjectResolver,
    /// Multi-reader change journals (see [`crate::change_journal`]). Created
    /// by the first [`World::open_change_cursor`]; until then every mutating
    /// path pays one atomic load for it. `OnceLock` rather than `Option` so a
    /// reader holding only `&World` can open a cursor.
    #[doc(hidden)] pub change_journals: std::sync::OnceLock<crate::change_journal::ChangeJournalHandle>,
    /// Counted-handle bookkeeping (see [`crate::handle_ledger`]) -- ALWAYS
    /// present, unlike the three optional capabilities above it. There is no
    /// attach/detach ceremony: handle counting must simply be correct with
    /// zero setup (see the module doc's "Internalized, not attached"
    /// section for why an attach-based seam was the wrong shape for this
    /// specifically). Every mutating path pays one `HashMap` probe
    /// (`collect_fn_for`) per touched component type to find that type's
    /// macro-generated handle collector; a miss (the overwhelming majority
    /// of component types, which have no `HandleId`/content-id-linked
    /// fields) costs nothing further. `Arc<Mutex<..>>`, not a bare
    /// `HashMap`, purely so [`Mut`]'s drop-time hook can hold an owned
    /// handle independent of `self`'s borrow -- same reason
    /// `change_tracker` above is `Arc`-wrapped, same
    /// `std::sync::Mutex` + `.lock().expect(..)` convention as
    /// `SharedChangeTracker`. Not
    /// feature-gated: handles are a domain-neutral concept with no GPU
    /// dependency whatsoever.
    #[doc(hidden)] pub handle_counts:
        std::sync::Arc<std::sync::Mutex<crate::handle_ledger::HandleCounts>>,
    /// The assets this world's components reference: their load state,
    /// versions and payloads, and in-flight loads. See [`crate::assets`].
    #[doc(hidden)] pub assets: crate::assets::AssetTable,
    /// Host-owned values that live and die with this world, one per type
    /// ([`World::extension`]).
    #[doc(hidden)] pub extensions: std::sync::Mutex<Extensions>,
    /// Seqlock stripes for shared-reference access ([`crate::shared`]); created by the first shared call, never touched by any other path.
    #[doc(hidden)] pub shared_stripes: crate::shared::SharedStripesCell,
    /// See [`Self::set_replication_slot_limit`].
    #[doc(hidden)]
    pub replication_slot_limit: u32,
    /// See [`Self::count_queries`].
    #[doc(hidden)]
    pub query_counter: crate::stats::QueryCounter,
}

/// [`World::extension`]'s storage.
pub type Extensions = AHashMap<std::any::TypeId, std::sync::Arc<dyn Any + Send + Sync>>;

impl World {
    /// Default of [`Self::set_replication_slot_limit`]: 16,777,216 slots, at most about
    /// 256 MiB of entity table. On the web, Android (the Quest included) and iOS it is
    /// 1,048,576 slots, at most about 16 MiB.
    pub const DEFAULT_REPLICATION_SLOT_LIMIT: u32 = if cfg!(any(
        target_arch = "wasm32",
        target_os = "android",
        target_os = "ios"
    )) {
        1 << 20
    } else {
        1 << 24
    };

    /// The most entity slots a replicated spawn may grow this world's table to.
    #[inline]
    pub fn replication_slot_limit(&self) -> u32 {
        self.replication_slot_limit
    }

    /// Bound the memory a delta can make this receiver allocate.
    ///
    /// [`crate::replication::Delta::apply`] places each spawn at the sender's entity index, so
    /// the table grows to the highest index received, at about 16 bytes a slot, and is not
    /// shrunk. A delta naming an index at or past `slots` is refused with
    /// [`crate::replication::ErrorCode::SlotLimit`] and changes nothing. Indices are recycled,
    /// so set this above the most entities the sender holds at once. Slots the table already
    /// has stay usable whatever the limit.
    #[inline]
    pub fn set_replication_slot_limit(&mut self, slots: u32) {
        self.replication_slot_limit = slots;
    }

    /// Whether a change tracker is currently attached (see
    /// [`Self::attach_change_tracker`]).
    pub fn has_change_tracker(&self) -> bool {
        self.change_tracker.is_some()
    }

    /// The currently-attached change tracker, if any —
    /// [`crate::replication::SharedChangeTracker`] is cheap to `Clone`, so
    /// callers that already kept their own copy from before
    /// [`Self::attach_change_tracker`] don't need this — it exists for the
    /// case where they didn't (e.g. draining it once per frame from
    /// wherever the frame loop lives, without also having to thread the
    /// original handle all the way there separately).
    pub fn change_tracker(&self) -> Option<&crate::replication::SharedChangeTracker> {
        self.change_tracker.as_ref()
    }

    /// The world's one `T`, created on first use and dropped with the world.
    ///
    /// For state a host derives from the world and keeps beside it, such as a
    /// lookup index kept current from a [change cursor](Self::open_change_cursor).
    /// Takes `&self` so a reader can create it; `T` holds its own lock if it
    /// changes. Not a component: queries and snapshots never see it.
    pub fn extension<T: Default + Send + Sync + 'static>(&self) -> std::sync::Arc<T> {
        let mut extensions = self.extensions.lock().unwrap_or_else(|poison| poison.into_inner());
        extensions
            .entry(std::any::TypeId::of::<T>())
            .or_insert_with(|| std::sync::Arc::new(T::default()))
            .clone()
            .downcast::<T>()
            .expect("World extension is stored under its own TypeId")
    }

    /// Start journaling changes to component `T` (if nothing already is) and
    /// return a cursor positioned after every change made so far. Takes
    /// `&self`, so a consumer holding only a shared borrow can open one. See
    /// [`crate::change_journal`] for the model: open, do one full scan, then
    /// call [`Self::read_changes`] each frame.
    pub fn open_change_cursor<T: Component>(&self) -> crate::change_journal::ChangeCursor {
        self.open_change_cursor_id(crate::component::component_id::<T>())
    }

    /// Call `callback` inside every write to a component of `object` (the
    /// object entity and, through the resolver, its component entities),
    /// with the component's new value; and once with
    /// [`ObjectEvent::Despawned`](crate::object_subscriptions::ObjectEvent::Despawned)
    /// when the object despawns, which ends the subscription. `None` for a
    /// dead `object`. See [`crate::object_subscriptions`] for the contract:
    /// the callback must not reach for the `World`.
    pub fn subscribe_object(
        &mut self,
        object: Entity,
        callback: impl Fn(Entity, &crate::object_subscriptions::ObjectEvent<'_>) + Send + Sync + 'static,
    ) -> Option<crate::object_subscriptions::SubscriptionId> {
        if !self.is_alive(object) {
            return None;
        }
        let handle = self.object_subscriptions.get_or_insert_with(Default::default);
        Some(crate::object_subscriptions::lock(handle).subscribe(object, std::sync::Arc::new(callback)))
    }

    /// Whether a GPU mirror is currently attached (see
    /// [`Self::attach_gpu_mirror`]).
    #[cfg(feature = "gpu")]
    pub fn has_gpu_mirror(&self) -> bool {
        self.gpu_mirror.is_some()
    }

    /// The currently-attached GPU mirror, if any — e.g. to reach
    /// [`crate::gpu::GpuMirrorHandle::generations`] for binding the
    /// liveness/generation buffer into a shader. `GpuMirrorHandle` is cheap
    /// to `Clone`, so callers that already kept their own copy from before
    /// [`Self::attach_gpu_mirror`] don't need this — it exists for the case
    /// where they didn't.
    #[cfg(feature = "gpu")]
    pub fn gpu_mirror(&self) -> Option<&crate::gpu::GpuMirrorHandle> {
        self.gpu_mirror.as_ref()
    }

    /// Add a component to an entity, migrating it to a new archetype if needed.
    ///
    /// If the entity already has a component of type `T`, the value is
    /// overwritten in place (no migration).  Otherwise the entity is moved to
    /// an archetype that includes `T`, preserving all existing component data.
    ///
    /// # Panics
    ///
    /// Panics if `entity` is dead.
    ///
    /// Records into the attached change tracker automatically, same as
    /// [`Self::spawn`] — see that method's doc.
    pub fn insert<T: Component>(&mut self, entity: Entity, value: T) {
        profiling::profile_scope_loc!("World::insert");
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.lock();
            self.insert_inner(entity, value, Some(&mut guard));
        } else {
            self.insert_inner(entity, value, None);
        }
    }

    /// Like [`insert`](Self::insert) but also records the change in
    /// `tracker`. Redundant with plain [`Self::insert`] once a change
    /// tracker is attached — see [`Self::spawn_tracked`]'s doc for why.
    pub fn insert_tracked<T: Component>(
        &mut self,
        entity: Entity,
        value: T,
        tracker: &mut ChangeTracker,
    ) {
        profiling::profile_scope_loc!("World::insert_tracked");
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.lock();
            self.insert_inner(entity, value, Some(&mut guard));
        } else {
            self.insert_inner(entity, value, Some(tracker));
        }
    }

    #[doc(hidden)] pub fn insert_inner<T: Component>(
        &mut self,
        entity: Entity,
        value: T,
        tracker: Option<&mut ChangeTracker>,
    ) {
        assert!(self.is_alive(entity), "insert on dead entity {entity}");
        self.insert_core(entity, TypedInsert(value), tracker);
    }

    /// The one insert path: typed [`Self::insert`] and erased
    /// [`Self::insert_dyn`] both land here, so they cannot drift apart in
    /// which write hooks run. `source` supplies only what genuinely differs
    /// between them -- how the value reaches its column. `entity` must be
    /// alive.
    #[doc(hidden)] pub fn insert_core<S: InsertSource>(
        &mut self,
        entity: Entity,
        source: S,
        mut tracker: Option<&mut ChangeTracker>,
    ) {
        let cid = source.component_id();
        let (old_arch_id, old_row) = {
            let s = &self.entity_slots[entity.index() as usize];
            (s.archetype, s.row as usize)
        };
        let is_new_insert = !Self::has_column_id(&self.archetypes[old_arch_id.0 as usize], cid);

        if !is_new_insert {
            // In-place update: the entity already has this component.
            //
            // GPU mirror: automatic, via a link-time dispatch registry keyed
            // by `cid` (see `crate::gpu::world_mirror`'s module docs for why
            // this is a registry lookup and not compile-time specialization).
            // Runs before the value moves into its column. `is_new_insert`
            // is false, so `Once`-mode `#[gpu]` fields skip this write.
            #[cfg(feature = "gpu")]
            if let Some(mirror) = &self.gpu_mirror {
                for dispatch in crate::gpu::world_mirror::dispatch_for(cid).unwrap_or_default() {
                    dispatch(mirror, entity.index(), source.value_ptr(), false);
                }
            }

            let col = Self::get_erased_mut(&mut self.archetypes[old_arch_id.0 as usize], cid)
                .expect("an in-place insert's column exists");

            // Handle-ledger swap detection (rehydrate-replace included --
            // this branch IS the replace): read the OUTGOING value BEFORE
            // it is overwritten, then report old-vs-new per handle field.
            // Equal ids ⇒ nothing (a routine re-insert of the same asset
            // must not churn counts); different ⇒ release old unless zero,
            // acquire new unless zero. See `handle_ledger::report_value_swap`
            // for why the rule lives in exactly one shared place.
            if let Some(collect) = crate::handle_ledger::collect_fn_for(cid) {
                // SAFETY: `old_row` is this live entity's row in this column.
                let old_ptr = unsafe { col.get_raw(old_row) };
                let mut counts = self
                    .handle_counts
                    .lock()
                    .expect("World handle_counts: mutex poisoned");
                crate::handle_ledger::report_value_swap(
                    &mut counts,
                    collect,
                    old_ptr,
                    source.value_ptr(),
                    (entity, cid),
                );
                crate::handle_ledger::report_value_replaced(
                    &mut counts,
                    collect,
                    source.value_ptr(),
                    (entity, cid),
                );
            }

            if let Some(t) = tracker.as_deref_mut() {
                // That it changed, like every other write: `Delta::read_values` reads the fields from the
                // world. The component's bytes are no field of it.
                t.record_component_change(entity, cid, 0, Vec::new());
            }
            source.overwrite(col.as_mut(), old_row);
            self.record_journal(entity, cid, crate::change_journal::ComponentChangeKind::Inserted);
            self.notify_object_write(entity, cid, crate::change_journal::ComponentChangeKind::Inserted);
            return;
        }

        // Archetype-graph edge cache (see `Archetype::add_edges`'s doc): a
        // transition already taken before is two Vec index reads, zero
        // allocation, zero hashing. Only a never-before-seen
        // (old_arch_id, cid) pair pays for rebuilding the key and hashing it
        // into `archetype_index`, once per pair, ever.
        let new_arch_id = match self.archetypes[old_arch_id.0 as usize].add_edge(cid) {
            Some(cached) => cached,
            None => {
                let new_key = self.archetypes[old_arch_id.0 as usize].key.with_id(cid);
                let id = self.get_or_create_archetype(new_key);
                self.archetypes[old_arch_id.0 as usize].set_add_edge(cid, id);
                id
            }
        };

        // Ensure the column exists in the destination (may be empty) before
        // migrating, so every column length stays in sync.
        Self::ensure_column(&mut self.archetypes[new_arch_id.0 as usize], &source);

        // Push the entity + migrate all existing components, then push the
        // new value; the destination entity vec has already grown by one.
        self.migrate_row(entity, old_arch_id, old_row, new_arch_id);
        self.push_new_value(new_arch_id, entity, source, &mut tracker);
    }

    /// Create `source`'s column in `arch` if it is missing.
    #[doc(hidden)] pub fn ensure_column<S: InsertSource>(arch: &mut Archetype, source: &S) {
        let cid = source.component_id();
        if let Some(existing) = Self::get_erased(arch, cid) {
            debug_assert_eq!(
                ErasedColumn::type_id(existing.as_ref()),
                source.value_type_id(),
                "insert column type collision at {cid:?}",
            );
        } else {
            Self::set_column(arch, cid, source.new_column());
        }
    }

    /// Push the FIRST value of `source`'s component for `entity`, whose
    /// entity row is already the last row of `arch_id`, and run every
    /// first-insert write hook. Shared by [`Self::insert_core`]'s migration
    /// path and bundle spawning ([`Self::push_new_component`]).
    #[doc(hidden)] pub fn push_new_value<S: InsertSource>(
        &mut self,
        arch_id: ArchetypeId,
        entity: Entity,
        source: S,
        tracker: &mut Option<&mut ChangeTracker>,
    ) {
        let cid = source.component_id();

        // GPU mirror (see `insert_core`'s in-place branch). First time this
        // entity gets ANY `#[gpu]`-bearing component: tell the liveness
        // mirror there is now something on the GPU at this row that needs a
        // generation entry -- see `GenerationMirror::note_gpu_bearing_insert`.
        // `is_new_insert` is true, so `Once`-mode fields write here.
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            if let Some(dispatches) = crate::gpu::world_mirror::dispatch_for(cid) {
                mirror
                    .generations()
                    .note_gpu_bearing_insert(entity.index(), entity.generation());
                for dispatch in dispatches {
                    dispatch(mirror, entity.index(), source.value_ptr(), true);
                }
            }
        }

        let arch = &mut self.archetypes[arch_id.0 as usize];
        Self::ensure_column(arch, &source);
        let col = Self::get_erased_mut(arch, cid).expect("column ensured above");
        source.push(col.as_mut());

        // Handle-ledger acquisition: acquire every nonzero handle the
        // freshly-pushed value carries. No swap comparison by definition --
        // there is no old value of this component on this entity. Reported
        // from the pushed element so the event reflects committed state.
        if let Some(collect) = crate::handle_ledger::collect_fn_for(cid) {
            // SAFETY: the column is non-empty; its last row was just pushed.
            let new_ptr = unsafe { col.get_raw(col.len() - 1) };
            let mut counts = self
                .handle_counts
                .lock()
                .expect("World handle_counts: mutex poisoned");
            crate::handle_ledger::report_value_acquire(&mut counts, collect, new_ptr, (entity, cid));
        }

        if let Some(t) = tracker.as_deref_mut() {
            // The value was moved into the column; record the change without
            // field data -- R2 schema encoding handles it.
            t.record_component_change(entity, cid, 0, Vec::new());
        }

        self.record_journal(entity, cid, crate::change_journal::ComponentChangeKind::Inserted);
        self.notify_object_write(entity, cid, crate::change_journal::ComponentChangeKind::Inserted);
    }

    /// Remove a component from an entity, returning its value.
    ///
    /// The entity is migrated to an archetype without `T`.  All other
    /// components are preserved.
    ///
    /// Returns `None` if the entity is dead or does not have component `T`.
    ///
    /// Records into the attached change tracker automatically, same as
    /// [`Self::spawn`] — see that method's doc.
    pub fn remove<T: Component>(&mut self, entity: Entity) -> Option<T> {
        profiling::profile_scope_loc!("World::remove");
        let removed = if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.lock();
            self.remove_inner(entity, Some(&mut guard))
        } else {
            self.remove_inner(entity, None)
        };
        removed
    }

    /// Like [`remove`](Self::remove) but also records the change in
    /// `tracker`. Redundant with plain [`Self::remove`] once a change
    /// tracker is attached — see [`Self::spawn_tracked`]'s doc for why.
    pub fn remove_tracked<T: Component>(
        &mut self,
        entity: Entity,
        tracker: &mut ChangeTracker,
    ) -> Option<T> {
        profiling::profile_scope_loc!("World::remove_tracked");
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.lock();
            return self.remove_inner(entity, Some(&mut guard));
        }
        self.remove_inner(entity, Some(tracker))
    }

    #[doc(hidden)] pub fn remove_inner<T: Component>(
        &mut self,
        entity: Entity,
        tracker: Option<&mut ChangeTracker>,
    ) -> Option<T> {
        // `remove_inner<T>` knows the concrete type, so the value comes out
        // of its `Column<T>` by a direct typed `swap_remove` -- no `Box`
        // round trip.
        self.remove_core(
            entity,
            crate::component::component_id::<T>(),
            tracker,
            |col, row| {
                col.as_any_mut()
                    .downcast_mut::<Column<T>>()
                    .expect("column type matches its ComponentId")
                    .data
                    .swap_remove(row)
            },
            |value| value as *const T as *const (),
            |value: &T| -> &dyn Any { value },
        )
    }

    /// The one removal path, shared by [`Self::remove`] and
    /// [`Self::remove_dyn`]. `take` moves the value out of its column;
    /// `value_ptr` points at the moved-out value for the handle ledger;
    /// `value_any` lends it to object subscribers.
    #[doc(hidden)] pub fn remove_core<R>(
        &mut self,
        entity: Entity,
        cid: ComponentId,
        tracker: Option<&mut ChangeTracker>,
        take: impl FnOnce(&mut dyn ErasedColumn, usize) -> R,
        value_ptr: impl FnOnce(&R) -> *const (),
        value_any: impl FnOnce(&R) -> &dyn Any,
    ) -> Option<R> {
        if !self.is_alive(entity) {
            return None;
        }
        // Resolved before the removal: the component being removed may be
        // what places `entity` in its object.
        let subscribers = self.object_subscribers(entity);
        let (old_arch_id, old_row) = {
            let s = &self.entity_slots[entity.index() as usize];
            (s.archetype, s.row as usize)
        };
        if !Self::has_column_id(&self.archetypes[old_arch_id.0 as usize], cid) {
            return None;
        }

        // Var-len GPU-pool release and GPU row clear for the ONE component
        // type being removed (SceneDB#57) -- its lifetime on this entity is
        // ending, same trigger as the despawn-wide version, scoped to just
        // this component. Keyed by `entity.index()`.
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            for release in crate::gpu::world_mirror::release_dispatch_for(cid).unwrap_or_default() {
                release(mirror, entity.index());
            }
            for clear in crate::gpu::world_mirror::clear_dispatch_for(cid).unwrap_or_default() {
                clear(mirror, entity.index());
            }
        }

        let removed_val = {
            let col = Self::get_erased_mut(&mut self.archetypes[old_arch_id.0 as usize], cid)
                .expect("column presence checked above");
            take(col.as_mut(), old_row)
        };

        // Handle-ledger release: the component's lifetime on this entity just
        // ended, so every nonzero handle it carried loses one reference --
        // the exact inverse of the first-insert acquisition. Fires before the
        // migration below (which only moves OTHER components' values
        // verbatim), from the extracted value itself.
        if let Some(collect) = crate::handle_ledger::collect_fn_for(cid) {
            let ptr = value_ptr(&removed_val);
            let mut counts = self
                .handle_counts
                .lock()
                .expect("World handle_counts: mutex poisoned");
            crate::handle_ledger::report_value_release(&mut counts, collect, ptr);
        }

        // Archetype-graph edge cache -- see `insert_core`'s identical use of
        // `add_edge`.
        let new_arch_id = match self.archetypes[old_arch_id.0 as usize].remove_edge(cid) {
            Some(cached) => cached,
            None => {
                let new_key = self.archetypes[old_arch_id.0 as usize].key.without_id(cid);
                let id = self.get_or_create_archetype(new_key);
                self.archetypes[old_arch_id.0 as usize].set_remove_edge(cid, id);
                id
            }
        };

        // Migrate everything except the removed component.
        self.migrate_row_skip(entity, old_arch_id, old_row, new_arch_id, cid);

        if let Some(t) = tracker {
            t.record_component_change(entity, cid, 0, Vec::new());
            // Unambiguous counterpart to the `record_component_change` call
            // above -- see `ChangeTracker::component_removals`'s doc.
            t.record_component_removal(entity, cid);
        }

        self.record_journal(entity, cid, crate::change_journal::ComponentChangeKind::Removed);
        if let Some((object, callbacks)) = subscribers {
            crate::object_subscriptions::deliver(
                &callbacks,
                object,
                crate::object_subscriptions::ObjectChange {
                    entity,
                    component: cid,
                    kind: crate::change_journal::ComponentChangeKind::Removed,
                    value: Some(value_any(&removed_val)),
                },
            );
        }

        Some(removed_val)
    }

    // Every read and write of a component asks these: one look each, so they
    // are here and not across the table (`BOUNDARY.md`, D1).

    /// Returns `true` if `entity` is still alive.
    ///
    /// Checks that the slot exists (index in bounds) and that the stored
    /// generation matches the entity handle's generation, meaning the slot
    /// hasn't been recycled since the handle was created.
    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        // A free slot can carry the very generation a handle off the wire names, so the
        // generation alone is not enough. The row mark sits in the same slot: no extra load.
        let slot = self.entity_slots.get(entity.index() as usize);
        slot.is_some_and(|s| s.generation == entity.generation() && s.row != EntitySlot::FREE_ROW)
    }

    /// Whether archetype `arch` has a column at `cid`.
    #[doc(hidden)]
    #[inline]
    pub fn has_column_id(arch: &Archetype, cid: ComponentId) -> bool {
        Self::get_erased(arch, cid).is_some()
    }

    /// Get a mutable reference to the `ErasedColumn` at `cid` in `arch`.
    #[doc(hidden)]
    #[inline]
    pub fn get_erased_mut(
        arch: &mut Archetype,
        cid: ComponentId,
    ) -> Option<&mut Box<dyn ErasedColumn>> {
        arch.columns.get_mut(cid.0 as usize)?.as_mut()
    }

    /// Get a shared reference to the `ErasedColumn` at `cid` in `arch`.
    #[doc(hidden)]
    #[inline]
    #[expect(clippy::borrowed_box, reason = "a column is stored boxed, and the move paths take the box")]
    pub fn get_erased(arch: &Archetype, cid: ComponentId) -> Option<&Box<dyn ErasedColumn>> {
        arch.columns.get(cid.0 as usize)?.as_ref()
    }

    /// Returns a shared reference to component `T` on `entity`, if present.
    #[inline]
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        // No scope: this is a per-entity accessor called thousands of times a
        // frame (a scope costs more than the read, and floods a recording).
        if !self.is_alive(entity) {
            return None;
        }
        let s = &self.entity_slots[entity.index() as usize];
        let arch = &self.archetypes[s.archetype.0 as usize];
        let cid = crate::component::component_id::<T>();
        Self::get_erased(arch, cid).and_then(|c| {
            c.as_any()
                .downcast_ref::<Column<T>>()
                .map(|col| &col.data[s.row as usize])
        })
    }

    /// Returns a mutable borrow of component `T` on `entity`, if present.
    ///
    /// The returned [`Mut<T>`] derefs to `&mut T` exactly like the old raw
    /// `&mut T` this used to return — every ordinary call site keeps working
    /// unchanged. The difference is what happens when it drops: if `T` has
    /// `#[gpu]` fields and a mirror is attached, the mutated value is written
    /// through to the GPU mirror then, the same way `World::insert` already
    /// does on every insert. See [`Mut`]'s doc for why this exists.
    #[inline]
    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<Mut<'_, T>> {
        profiling::profile_scope_loc!("World::get_mut");
        if !self.is_alive(entity) {
            return None;
        }
        let (arch_id, row) = {
            let s = &self.entity_slots[entity.index() as usize];
            (s.archetype, s.row as usize)
        };
        let cid = crate::component::component_id::<T>();
        let subscribers = self.object_subscribers(entity);
        let value =
            Self::get_erased_mut(&mut self.archetypes[arch_id.0 as usize], cid).and_then(|c| {
                c.as_any_mut()
                    .downcast_mut::<Column<T>>()
                    .map(|col| &mut col.data[row])
            })?;
        let hooks = MutHooks::new(
            HookSources {
                #[cfg(feature = "gpu")]
                gpu_mirror: self.gpu_mirror.as_ref(),
                change_tracker: self.change_tracker.as_ref(),
                                change_journals: &self.change_journals,
                handle_counts: &self.handle_counts,
                subscribers,
            },
            entity,
            cid,
            &*value as *const T as *const (),
            &*value as &dyn Any as *const dyn Any,
        );
        Some(Mut::new(value, hooks))
    }

    /// The components `entity` currently has, or an empty iterator if it is
    /// not alive. Order is unspecified.
    pub fn component_ids(&self, entity: Entity) -> impl Iterator<Item = ComponentId> + '_ {
        self.locate(entity)
            .map(|(arch, _)| self.archetypes[arch.0 as usize].active_cids.as_slice())
            .unwrap_or(&[])
            .iter()
            .copied()
    }

    /// Edge-cached "insert `T`" archetype-graph step -- the exact same
    /// cache-or-rebuild-key logic `insert_inner` uses for a single
    /// component, extracted so [`crate::bundle::Bundle`] impls can chain it
    /// once per component without duplicating the branch. Each call after
    /// the first for a given `(from, T)` pair is two `Vec` index reads, no
    /// allocation, no hashing -- see [`Archetype::add_edges`]'s doc for why.
    #[doc(hidden)] pub fn step_add_edge<T: Component>(&mut self, from: ArchetypeId) -> ArchetypeId {
        let cid = crate::component::component_id::<T>();
        match self.archetypes[from.0 as usize].add_edge(cid) {
            Some(cached) => cached,
            None => {
                let new_key = self.archetypes[from.0 as usize].key.with::<T>();
                let id = self.get_or_create_archetype(new_key);
                self.archetypes[from.0 as usize].set_add_edge(cid, id);
                id
            }
        }
    }

    /// Push one [`crate::bundle::Bundle`] component's value as a BRAND NEW
    /// column entry onto `arch_id`, at the row `entity` already occupies
    /// there (the caller -- [`World::spawn_bundle_inner`] -- pushes `entity`
    /// onto `arch_id.entities` before calling this for any of the bundle's
    /// components, so every column's `Vec::push` here keeps that same row
    /// index in sync across every column, exactly like `insert_inner`'s
    /// "phase 1 migrate, phase 2 push new value" ordering does for a single
    /// component).
    ///
    /// Runs through [`Self::push_new_value`], the same first-insert path
    /// `insert`'s migration branch uses, so a bundle component gets every
    /// first-insert hook a single insert gets (GPU mirror with
    /// `is_new_insert = true`, liveness, handle-ledger acquisition, change
    /// tracker and journals).
    #[doc(hidden)] pub fn push_new_component<T: Component>(
        &mut self,
        arch_id: ArchetypeId,
        entity: Entity,
        value: T,
        tracker: &mut Option<&mut ChangeTracker>,
    ) {
        self.push_new_value(arch_id, entity, TypedInsert(value), tracker);
    }

    #[doc(hidden)] pub fn reserve_component_column<T: Component>(
        &mut self,
        arch_id: ArchetypeId,
        additional: u32,
    ) {
        let cid = crate::component::component_id::<T>();
        let arch = &mut self.archetypes[arch_id.0 as usize];
        let idx = cid.0 as usize;
        if arch.columns.get(idx).and_then(|c| c.as_ref()).is_none() {
            Self::set_column(arch, cid, Box::new(Column::<T>::new()));
        }
        self.archetypes[arch_id.0 as usize].columns[idx]
            .as_mut()
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Column<T>>()
            .unwrap()
            .data
            .reserve(additional as usize);
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct WorldWorldFns via (crate::boundary::api().world_world);
    impl World {
        /// Create an empty world with one empty archetype and no entities.
        pub fn new() -> World;
        /// Install an optional callback used by external SceneDB inspector bridges.
        /// The callback is invoked after public world mutations and GPU flushes.
        #[cfg(feature = "telemetry")]
        pub fn set_inspector_callback(&mut self, callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>);
        /// Install the metadata-only callback used by live tooling. Unlike
        /// [Self::set_inspector_callback], this never traverses ECS rows.
        #[cfg(feature = "telemetry")]
        pub fn set_inspector_metadata_callback(&mut self, callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>);
        /// Install the request half of the live inspector bridge. The queue is
        /// fed by the agent's shared-memory reader thread and drained only at an
        /// explicit frame boundary by [Self::publish_inspector_snapshot].
        #[cfg(feature = "telemetry")]
        pub fn set_inspector_request_queue(&mut self, queue: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<Vec<u8>>>>);
        /// Install the response sink used by the agent to publish selective
        /// detail responses. GPU responses are delivered later from a worker.
        #[cfg(feature = "telemetry")]
        pub fn set_inspector_response_callback(&mut self, callback: std::sync::Arc<dyn Fn(Vec<u8>) + Send + Sync>);
        /// Like [`Self::new`], already wired to `tracker` — the constructor
        /// counterpart of [`Self::attach_change_tracker`], for a caller that
        /// knows its tracker up front (mirrors [`crate::SceneDb::new_with_gpu_mirror`]'s
        /// shape for the GPU mirror).
        pub fn new_with_change_tracker(tracker: crate::replication::SharedChangeTracker) -> World;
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
        pub fn attach_change_tracker(&mut self, tracker: crate::replication::SharedChangeTracker);
        /// Detach the change tracker, if any — subsequent plain
        /// `spawn`/`insert`/`remove`/`despawn`/`get_mut` calls stop recording
        /// (existing `_tracked` call sites are unaffected either way).
        pub fn detach_change_tracker(&mut self) -> Option<crate::replication::SharedChangeTracker>;
        /// Monotonic count of every mutation this world has recorded, or `0` when no
        /// change tracker is attached. Two equal readings mean nothing changed between
        /// them -- the cheap "is the world dirty?" check for idle frames and panels.
        pub fn revision(&self) -> u64;
        /// Untyped [`Self::open_change_cursor`].
        pub fn open_change_cursor_id(&self, component: ComponentId) -> crate::change_journal::ChangeCursor;
        /// Append every change recorded for `cursor`'s component type since the
        /// cursor's last read to `out`, in order, and advance the cursor. Other
        /// readers are unaffected. Returns [`crate::change_journal::ChangeRead::Overflowed`]
        /// (appending nothing) when the journal evicted unread entries, or once
        /// for a cursor opened on another `World` (rebinding it here); rescan in
        /// that case.
        pub fn read_changes(&self, cursor: &mut crate::change_journal::ChangeCursor, out: &mut Vec<crate::change_journal::ComponentChange>) -> crate::change_journal::ChangeRead;
        /// Set how an entity maps to the object its components belong to (see
        /// [`crate::object_subscriptions`]). The default maps every entity to
        /// itself. A host keeping an object's components on their own entities
        /// maps those to their owner, so an object subscription covers them.
        pub fn set_object_resolver(&mut self, resolver: crate::object_subscriptions::ObjectResolver);
        /// The object `entity` belongs to, by this world's resolver.
        pub fn object_of(&self, entity: Entity) -> Entity;
        /// End a subscription. `false` if it already ended (unsubscribed, or its
        /// object despawned).
        pub fn unsubscribe_object(&mut self, id: crate::object_subscriptions::SubscriptionId) -> bool;
        /// The object `entity` belongs to and the callbacks watching it, or
        /// `None` when nobody watches it (always, in a world without
        /// subscriptions).
        #[doc(hidden)]
        pub fn object_subscribers(&self, entity: Entity) -> Option<(Entity, Vec<crate::object_subscriptions::ObjectCallback>)>;
        /// Tell `entity`'s object subscribers that `component` changed; the
        /// value delivered is the stored one.
        #[doc(hidden)]
        pub fn notify_object_write(&self, entity: Entity, component: ComponentId, kind: crate::change_journal::ComponentChangeKind);
        #[doc(hidden)]
        pub fn record_journal(&self, entity: Entity, component: ComponentId, kind: crate::change_journal::ComponentChangeKind);
        /// Current live reference count for `id` across every component in this
        /// `World` -- `0` for an id never acquired or already fully released.
        /// O(1): one lock + one `HashMap` probe, no scan. This is the FAST path;
        /// see [`Self::handle_audit`] for the independent ground-truth version
        /// tests cross-check it against.
        pub fn handle_ref_count(&self, id: crate::handle_ledger::HandleId) -> i64;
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
        pub fn handle_audit(&self) -> Vec<(crate::handle_ledger::HandleId, i64)>;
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
        pub fn attach_gpu_mirror(&mut self, mirror: crate::gpu::GpuMirrorHandle);
        /// Detach the GPU mirror, if any — subsequent inserts stop writing to
        /// the GPU (existing GPU-side data is left as-is, now unmaintained).
        #[cfg(feature = "gpu")]
        pub fn detach_gpu_mirror(&mut self) -> Option<crate::gpu::GpuMirrorHandle>;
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
        pub fn flush_gpu_mirror(&self, queue: &wgpu::Queue) -> Option<crate::gpu::SyncStats>;
        /// Publish the current CPU and GPU state to an installed inspector bridge.
        /// Call this after the GPU flush has returned, never from inside a
        /// storage-locking operation.
        pub fn publish_inspector_snapshot(&self);
        /// Tier demand verb (`touch(id | row, range | whole, target_tier)`),
        /// threaded to the attached mirror's store. Movement happens at the
        /// next [`Self::flush_gpu_mirror`] — see `gpu::tier`'s module doc for
        /// the full contract and the ordering promise. Requires a mirror to be
        /// attached; otherwise a loud [`TierError::NotConfigured`](crate::gpu::TierError)
        /// (a `World` with no GPU seam has no tiers to move).
        #[cfg(feature = "gpu")]
        pub fn touch_tier(&self, sel: crate::gpu::TierSelector, span: crate::gpu::TierSpan, target: crate::gpu::Tier) -> Result<(), crate::gpu::TierError>;
        /// Withdraw-demand counterpart to [`Self::touch_tier`] — see that
        /// method and `gpu::tier`'s module doc.
        #[cfg(feature = "gpu")]
        pub fn release_tier(&self, sel: crate::gpu::TierSelector, span: crate::gpu::TierSpan) -> Result<(), crate::gpu::TierError>;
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
        pub fn reserve_gpu_mirror_capacity(&self, queue: &wgpu::Queue, n: u32) -> Option<Result<(), crate::gpu::CapacityError>>;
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
        pub fn shrink_gpu_mirror_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32);
        /// Debug assertion: every archetype's column lengths must equal its entity
        /// count.  Panics on the first mismatch.  Compiled out in release builds
        /// (the loop body becomes a no-op).
        pub fn assert_archetype_consistency(&self);
        /// Pre-allocate storage for `count` entities.  Call before a batch spawn
        /// loop to avoid repeated capacity-doubling reallocations of the slot vec
        /// and the empty archetype's entity vec.
        pub fn reserve_entities(&mut self, count: u32);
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
        pub fn spawn(&mut self) -> Entity;
        /// Like [`spawn`](Self::spawn) but also records the spawn in `tracker`.
        ///
        /// Redundant with plain [`Self::spawn`] once a change tracker is
        /// attached via [`Self::attach_change_tracker`] — in that case this
        /// records into the ATTACHED tracker (same as `spawn` would), not
        /// `tracker`, so the two spellings can't silently diverge once a
        /// `World` opts into automatic tracking. `tracker` is only actually
        /// used when nothing is attached, preserving this method's exact prior
        /// behavior for a `World` that never calls `attach_change_tracker`.
        pub fn spawn_tracked(&mut self, tracker: &mut ChangeTracker) -> Entity;
        #[doc(hidden)]
        pub fn spawn_inner(&mut self, tracker: Option<&mut ChangeTracker>) -> Entity;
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
        pub fn despawn(&mut self, entity: Entity) -> bool;
        /// Like [`despawn`](Self::despawn) but also records the despawn in
        /// `tracker`. Redundant with plain [`Self::despawn`] once a change
        /// tracker is attached — see [`Self::spawn_tracked`]'s doc for why.
        pub fn despawn_tracked(&mut self, entity: Entity, tracker: &mut ChangeTracker) -> bool;
        /// Ensure the columns vec is large enough for `cid`, then set it.
        #[doc(hidden)]
        pub fn set_column(arch: &mut Archetype, cid: ComponentId, col: Box<dyn ErasedColumn>);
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
        pub fn insert_dyn(&mut self, entity: Entity, value: Box<dyn Any + Send + Sync>) -> Result<ComponentId, InsertDynError>;
        /// Remove `component` from `entity` without knowing its type, returning
        /// the owned value boxed.
        ///
        /// Runs the same removal path as [`Self::remove`]: the GPU row is
        /// cleared and var-len allocations released, the handle ledger releases
        /// the value's handles, and the change tracker and change journals
        /// record the removal. `None` if `entity` is dead or
        /// does not have `component`.
        pub fn remove_dyn(&mut self, entity: Entity, component: ComponentId) -> Option<Box<dyn Any + Send + Sync>>;
        /// Whether `entity` is alive and currently has the component `component`.
        pub fn has_component(&self, entity: Entity, component: ComponentId) -> bool;
        /// Shared, type-erased access to `entity`'s `component`: a `&dyn Any`
        /// of the component's own type (so `downcast_ref::<T>()` works).
        /// `None` if the entity is dead or lacks the component.
        pub fn get_dyn(&self, entity: Entity, component: ComponentId) -> Option<&dyn Any>;
        /// Mutable, type-erased access to `entity`'s `component`. The returned
        /// [`MutDyn`] fires write hooks (GPU mirror, change tracker,
        /// change journals, handle ledger) when mutable access is requested. Use
        /// `downcast_ref` for reads that should not report a mutation.
        pub fn get_dyn_mut(&mut self, entity: Entity, component: ComponentId) -> Option<MutDyn<'_>>;
        /// `(archetype, row)` of a live entity.
        #[doc(hidden)]
        pub fn locate(&self, entity: Entity) -> Option<(ArchetypeId, usize)>;
        #[doc(hidden)]
        pub fn get_or_create_archetype(&mut self, key: ArchetypeKey) -> ArchetypeId;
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
        #[doc(hidden)]
        pub fn migrate_row(&mut self, entity: Entity, old_arch_id: ArchetypeId, old_row: usize, new_arch_id: ArchetypeId);
        /// Move all components EXCEPT `skip_cid` and push the entity into the
        /// destination archetype.
        ///
        /// Same ordering as [`migrate_row`]: entity first, then columns, then
        /// slot updates.
        #[doc(hidden)]
        pub fn migrate_row_skip(&mut self, entity: Entity, old_arch_id: ArchetypeId, old_row: usize, new_arch_id: ArchetypeId, skip_cid: ComponentId);
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

/// Why [`World::insert_dyn`] refused a value. Each variant hands the value
/// back untouched.
#[derive(Debug)]
pub enum InsertDynError {
    /// The target entity is not alive.
    DeadEntity {
        entity: Entity,
        value: Box<dyn Any + Send + Sync>,
    },
    /// The value's concrete type was never registered with
    /// [`crate::component::register_component`].
    Unregistered { value: Box<dyn Any + Send + Sync> },
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct InsertDynErrorWorldFns via (crate::boundary::api().world_insertdynerror);
    impl InsertDynError {
        /// The value that was not inserted.
        pub fn into_value(self) -> Box<dyn Any + Send + Sync>;
    }
}

impl std::fmt::Display for InsertDynError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct InsertDynErrorDisplayFns via (crate::boundary::api().world_insertdynerror_display);
    impl InsertDynError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
    }
}

impl std::error::Error for InsertDynError {}

/// The parts of an insert that differ between a typed value and an erased
/// boxed one. Everything else -- every write hook -- lives once, in
/// [`World::insert_core`] and [`World::push_new_value`].
#[doc(hidden)] pub trait InsertSource {
    fn component_id(&self) -> ComponentId;
    fn value_type_id(&self) -> std::any::TypeId;
    /// Points at the value while `self` still owns it.
    fn value_ptr(&self) -> *const ();
    fn new_column(&self) -> Box<dyn ErasedColumn>;
    /// Replace the value at `row` of `col`, dropping the old one.
    fn overwrite(self, col: &mut dyn ErasedColumn, row: usize);
    fn push(self, col: &mut dyn ErasedColumn);
}

#[doc(hidden)] pub struct TypedInsert<T>(#[doc(hidden)] pub T);

impl<T: Component> InsertSource for TypedInsert<T> {
    #[inline]
    fn component_id(&self) -> ComponentId {
        crate::component::component_id::<T>()
    }
    fn value_type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<T>()
    }
    #[inline]
    fn value_ptr(&self) -> *const () {
        &self.0 as *const T as *const ()
    }
    fn new_column(&self) -> Box<dyn ErasedColumn> {
        Box::new(Column::<T>::new())
    }
    #[inline]
    fn overwrite(self, col: &mut dyn ErasedColumn, row: usize) {
        col.as_any_mut()
            .downcast_mut::<Column<T>>()
            .expect("column type matches its ComponentId")
            .data[row] = self.0;
    }
    #[inline]
    fn push(self, col: &mut dyn ErasedColumn) {
        col.as_any_mut()
            .downcast_mut::<Column<T>>()
            .expect("column type matches its ComponentId")
            .data
            .push(self.0);
    }
}
