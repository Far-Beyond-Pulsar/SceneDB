//! Tiered-storage substrate (SceneDB#61 §4–§5): intrinsic Disk ⇄ RAM ⇄ VRAM
//! residency for any field, fully internal to SceneDB. This module owns the
//! SHARED machinery every storage class rides — the demand verbs' bookkeeping,
//! the transition queue flush executes, the LRU/budget policy, the two
//! SceneDB-owned byte arenas (RAM staging + Disk spill), the pending-fetch
//! registry behind value-or-[`Pending`] CPU reads, and the SceneDB-owned
//! texture bindings promotions materialize into. Per-resource RESIDENCY
//! RECORDS deliberately do NOT live here: they live in each class's own
//! entry table, exactly where the issue puts them —
//! [`super::interned_pool::InternedVarLenPool`]'s per-id entries (static
//! class), [`super::var_len_pool::VarLenGpuPool`]'s freelist-parallel
//! sidecar (dynamic pool payloads), and this module's own lazy-grown
//! per-row tables (fixed-size mirrored rows — grown exactly like
//! `GenerationMirror`'s `gpu_mirrored_rows`).
//!
//! # Contract
//!
//! - **Tiers are exclusive, metadata-authoritative**: an entry's `tier` byte
//!   names the ONE tier the engine considers authoritative for its bytes.
//!   **Default tier on write = RAM** for all three storage classes: a write
//!   lands its resource at `Ram` (for pool payloads, a staging copy is taken
//!   at the write — the cheapest moment the bytes exist on the CPU; for
//!   fixed-size rows the existing dirty-tracked CPU shadow IS the RAM home,
//!   zero marginal bytes; for static/interned entries the record is
//!   metadata-only — see below). Absence of an entry READS AS `Ram`
//!   generation 0, so untouched resources cost nothing.
//! - **Transitions execute only at flush**: [`crate::gpu::SceneGpuStore::
//!   touch_tier`]/[`release_tier`](crate::gpu::SceneGpuStore::release_tier)
//!   enqueue intents (updating `last_use` immediately — that part is
//!   demand, not movement); the next flush executes them in queue order,
//!   liveness-guarded, budget-admitted. Touches issued before a submit are
//!   complete before it — the ordering promise downstream consumers rely on
//!   is simply flush ordering discipline: `World::flush_gpu_mirror` runs
//!   dirty-column uploads first, THEN tier transitions, all issued to the
//!   same in-order `wgpu::Queue`; anything queued before that call has its
//!   final tier state committed before the call returns (GPU-side effects
//!   are ordered behind it in queue submission order, like every other
//!   write this crate issues).
//! - **Liveness-guarded commits**: before committing any intent, flush
//!   re-validates the target's IDENTITY — the record still exists and, for
//!   pool slots, the selector's element count still matches. A resource
//!   freed mid-flight (an interned entry dropping to zero references, a
//!   var-len allocation freed, or its offset recycled to a different-size
//!   tenant) CANCELS the intent — nothing is uploaded, freed, or recorded;
//!   no orphaned ranges survive a cancelled transition (counted in
//!   [`TierStats::cancelled`]). Generation EQUALITY is deliberately NOT
//!   part of transition guarding: generations advance via the resource's
//!   OWN queued transitions, so strict equality would cancel benign
//!   same-id sequences racing their own execution (cross-thread flushes
//!   drain shards concurrently). Generations guard RESOLVES instead, where
//!   a moved-bytes aliasing hazard actually exists (#61 test 5).
//! - **Generation guards**: every committed DEMOTION bumps the entry's
//!   generation. Resolves carry the generation they validated against;
//!   resolving with a stale one errors loudly
//!   ([`TierError::StaleGeneration`]) — never silently aliases moved bytes
//!   (`tests/stale_handle.rs` precedent, applied to residency instead of
//!   slots).
//! - **Stable mapping**: promoting/demoting never invalidates a published
//!   bind-slot. Pool ranges come and go behind the pool's existing
//!   freelist; column buffers keep their identities; contents change behind
//!   generation-guarded handles. A promoted pool payload occupies a fresh
//!   range whose location readers discover through the same handles they
//!   already hold (`VarLenHandle` columns / `resolve`), not through addresses
//!   baked in before the flight.
//! - **LRU + budgets**: `last_use` is stamped on every touch/write from a
//!   process-wide monotonic clock. Budget admission for VRAM placements is
//!   checked per rank-unit at flush; overflow evicts least-recently-used
//!   DYNAMIC residents (never pinned static floors — statics are not
//!   candidates by construction) until it fits, declining loudly
//!   ([`TierError::BudgetExhausted`] surfaces as a declined transition in
//!   [`TierStats::declined_budget`]) only if even a fully-evicted budget
//!   cannot admit the unit. RAM-budget overflow is reconciled at flush by
//!   spilling least-recently-used STAGING to the disk arena (write-path
//!   staging itself never fails — it is best-effort cache; budgets converge
//!   at the boundary).
//! - **Static vs dynamic comes from mirror modes** (#61 §2): interned /
//!   `mirror = Once` entries are STATIC — recorded once at intern, pinned
//!   while referenced, demote only at drop-to-zero (which is #632's
//!   deterministic free removing the whole record). Their ordinary mirror
//!   upload is untouched — byte-identical behavior is the hard gate this
//!   design is shaped around; the tier engine owns NOTHING physical for a
//!   static entry, it only audits and pins. `DirtyTracked`-provenance
//!   resources are DYNAMIC — full runtime movement per the verbs.
//! - **CPU reads are tier-transparent**: [`TierPeek`] answers
//!   `Resident { generation }` or [`Pending`](TierPeek::Pending); completing
//!   a pending fetch after the flush executes its un-spill yields the bytes
//!   EXACTLY ONCE ([`TierError::AlreadyCompleted`] forever after — the
//!   fetch's completion slot is consumed, making double completion
//!   structurally impossible, not merely forbidden).
//! - **Concurrency shape**: arenas, the fetch registry, and the pending
//!   queue are sharded/locked independently; pool sidecars ride each pool's
//!   existing inner lock; row tables are per-column locks. No lock ordered
//!   engine-class ↔ pool-class ever nests (the engine holds no storage
//!   references at all — the store mediates every cross-class step), so
//!   there is no deadlock lattice to reason about beyond "leaf locks only".
//!
//! # Cost model
//!
//! - **Write paths**: pool payloads pay one memcpy + one sidecar-map op at
//!   `write_var_row` (the bytes are in registers anyway); fixed-size rows
//!   pay ZERO (lazy entries; absence = Ram); statics pay one small record
//!   fill at intern. Steady-state touch/release on existing entries: one
//!   clock increment, one entry-field write, one `Vec` push into a
//!   pre-warmed shard — allocation-free (amortized; shard vectors are
//!   reserved at configure time and recycle).
//! - **Flush**: linear in queued transitions + one global LRU candidate
//!   sort when budgets overflow (bulk boundary operation, deliberately NOT
//!   allocation-free — it is the batch path, mirroring how
//!   `execute_transitions` treats its own boundary work).
//! - **Memory**: RAM staging ≈ one copy per dynamic pool payload (rows ride
//!   shadows; statics ride nothing); disk arena grows only under spill;
//!   VRAM accounting tracks exactly the ranges the engine placed.
//!
//! # What is NOT covered (deliberately)
//!
//! No format parsing, no "mip" concept, no rendering concepts — ranks and
//! ranges only (see [`super::tier_layout`]); texture materialization treats
//! a bound texture purely as "a bound resource bytes land in", with
//! dimensions/format supplied wholesale by the one consumer config call.
//! No real file I/O: the Disk tier is a SceneDB-owned in-process spill
//! arena — pluggable remote storage is a downstream concern this crate
//! deliberately does not model. No GPU→CPU readback in this substrate:
//! CPU reads serve RAM/Disk-tier data (a static VRAM-only entry reads
//! through the pre-existing row-indexed mirrors, not through here).
//! Demotion does not scrub GPU bytes it leaves behind — it withdraws the
//! guarantee (generation bump + loud stale resolves); the next promotion
//! re-signs the contents.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::tier::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::TypeId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::buffer_registry::BufferKey;
use super::tier_layout::{execution_plan, RankUnit};
use crate::component::ComponentId;
use crate::handle_ledger::HandleId;





// ── Public vocabulary ─────────────────────────────────────────────────────



pub(crate) trait TierGpuTierImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_lower(self) -> Option<Tier>;
    #[allow(dead_code, clippy::all)]
    fn imp_from_u8(b: u8) -> Option<Tier>;
}

impl TierGpuTierImpl for Tier {
    /// One rung DOWN the ladder (`Vram -> Ram -> Disk`); `Disk` stays put.
    #[inline]
     fn imp_lower(self) -> Option<Tier> {
        match self {
            Tier::Vram => Some(Tier::Ram),
            Tier::Ram => Some(Tier::Disk),
            Tier::Disk => None,
        }
    }

    #[inline]
     fn imp_from_u8(b: u8) -> Option<Tier> {
        match b {
            0 => Some(Tier::Disk),
            1 => Some(Tier::Ram),
            2 => Some(Tier::Vram),
            _ => None,
        }
    }

}

pub(crate) const API_GPU_TIER_TIER: pulsar_scenedb::gpu::tier::TierGpuTierFns = pulsar_scenedb::gpu::tier::TierGpuTierFns {
    lower: <Tier as TierGpuTierImpl>::imp_lower,
    from_u8: <Tier as TierGpuTierImpl>::imp_from_u8,
};










pub(crate) trait TierErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl TierErrorDisplayImpl for TierError {
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TierError::NotConfigured => write!(f, "tier subsystem not configured (call configure_tiers first)"),
            TierError::UnknownResource => write!(f, "selector names no live tiered resource"),
            TierError::Pinned => write!(f, "entry is a pinned static (referenced); demotion refused"),
            TierError::StaleGeneration { expected, current } => {
                write!(f, "stale resolve: expected generation {expected}, current is {current}")
            }
            TierError::StaleHandle => write!(f, "stale var-len handle: count disagrees with the live allocation"),
            TierError::LengthMismatch { expected, provided } => {
                write!(f, "tier_read output window is {provided} bytes; payload is {expected}")
            }
            TierError::BudgetExhausted { needed, budget } => {
                write!(f, "budget exhausted: need {needed} bytes against budget {budget} with nothing evictable left")
            }
            TierError::AlreadyCompleted => write!(f, "tier fetch already completed (completion is exactly-once)"),
            TierError::NotYetReady => write!(f, "tier fetch not yet executed -- flush first"),
            TierError::ReadUnsupported => write!(f, "CPU reads unsupported for this entry's residency (VRAM-only static)"),
        }
    }
}

pub(crate) const API_GPU_TIER_TIERERROR_DISPLAY: pulsar_scenedb::gpu::tier::TierErrorDisplayFns = pulsar_scenedb::gpu::tier::TierErrorDisplayFns {
    fwd_display_fmt: <TierError as TierErrorDisplayImpl>::imp_fwd_display_fmt,
};









pub(crate) trait TierStatsAddAssignImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_addassign_add_assign(&mut self, rhs: Self);
}
impl TierStatsAddAssignImpl for TierStats {
    fn imp_fwd_addassign_add_assign(&mut self, rhs: Self) {
        self.promoted += rhs.promoted;
        self.demoted += rhs.demoted;
        self.spilled += rhs.spilled;
        self.unspilled += rhs.unspilled;
        self.cancelled += rhs.cancelled;
        self.declined_budget += rhs.declined_budget;
        self.pressure_spilled += rhs.pressure_spilled;
    }
}

pub(crate) const API_GPU_TIER_TIERSTATS_ADDASSIGN: pulsar_scenedb::gpu::tier::TierStatsAddAssignFns = pulsar_scenedb::gpu::tier::TierStatsAddAssignFns {
    fwd_addassign_add_assign: <TierStats as TierStatsAddAssignImpl>::imp_fwd_addassign_add_assign,
};

// ── Internal records ──────────────────────────────────────────────────────







/// Folds one target's drained intent sequence into its net effect. Under
/// concurrent flushes, per-id FIFO across BATCH boundaries cannot hold
/// (drain-then-execute lets batch-B execute an intent while batch-A still
/// holds an earlier sibling), so raw sequential replay is unsound.
/// Absolute-demand intents ([`TransitionKind::SetTo`]) commute under
/// LAST-WINS — whichever verb issued last observed the freshest live state,
/// so its target is authoritative. Relative intents (rank-scoped partial
/// demotes) do NOT commute; groups containing them execute sequentially,
/// unfolded, with the documented limitation that their cross-batch ordering
/// relies on same-id FIFO within a single drain.
pub(crate) fn fold_kinds(kinds: &[TransitionKind]) -> Vec<TransitionKind> {
    if kinds.len() <= 1 {
        return kinds.to_vec();
    }
    let all_absolute = kinds.iter().all(|k| matches!(k, TransitionKind::SetTo { .. }));
    if all_absolute {
        match kinds.last() {
            Some(last) => vec![*last],
            None => Vec::new(),
        }
    } else {
        kinds.to_vec()
    }
}




pub(crate) trait RowTierTableGpuTierImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn grow_to(&mut self, row: usize);
}

impl RowTierTableGpuTierImpl for RowTierTable {
     fn new() -> Self {
        Self {
            tier: Vec::new(),
            generation: Vec::new(),
            last_use: Vec::new(),
            resident_through: Vec::new(),
            seg_ranges: Vec::new(),
            spilled: Vec::new(),
            disk_slot: Vec::new(),
            present: Vec::new(),
            last_seq: Vec::new(),
        }
    }

    /// Grows all parallel columns to cover `row`, seeding defaults
    /// (`Ram`, gen 0, nothing resident). Returns the row index.
     fn grow_to(&mut self, row: usize) {
        if row >= self.tier.len() {
            let n = row + 1 - self.tier.len();
            self.tier.extend(std::iter::repeat_n(Tier::Ram.as_u8(), n));
            self.generation.extend(std::iter::repeat_n(0u64, n));
            self.last_use.extend(std::iter::repeat_n(0u64, n));
            self.resident_through.extend(std::iter::repeat_n(0u32, n));
            self.seg_ranges.extend(std::iter::repeat_n(Vec::new(), n));
            self.spilled.extend(std::iter::repeat_n(false, n));
            self.disk_slot.extend(std::iter::repeat_n(NO_SLOT, n));
            self.present.extend(std::iter::repeat_n(false, n));
            self.last_seq.extend(std::iter::repeat_n(0u64, n));
        }
    }

}








// ── Arenas ────────────────────────────────────────────────────────────────



pub(crate) trait ByteArenaGpuTierImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn put(&mut self, bytes: Box<[u8]>) -> u32;
    #[allow(dead_code, clippy::all)]
    fn take(&mut self, slot: u32) -> Option<Box<[u8]>>;
    #[allow(dead_code, clippy::all)]
    fn slot_slice(&self, slot: u32) -> Option<&[u8]>;
    #[allow(dead_code, clippy::all)]
    fn discard(&mut self, slot: u32) -> Option<u64>;
}

impl ByteArenaGpuTierImpl for ByteArena {
    fn new() -> Self {
        Self { slots: Vec::new(), free: Vec::new(), used: 0 }
    }

    fn put(&mut self, bytes: Box<[u8]>) -> u32 {
        self.used += bytes.len() as u64;
        match self.free.pop() {
            Some(idx) => {
                self.slots[idx as usize] = Some(bytes);
                idx
            }
            None => {
                self.slots.push(Some(bytes));
                (self.slots.len() - 1) as u32
            }
        }
    }

    fn take(&mut self, slot: u32) -> Option<Box<[u8]>> {
        let bytes = self.slots.get_mut(slot as usize)?.take()?;
        self.used -= bytes.len() as u64;
        self.free.push(slot);
        Some(bytes)
    }

    /// Borrows the slot's full byte slice (windowed copies build on this).
    fn slot_slice(&self, slot: u32) -> Option<&[u8]> {
        self.slots.get(slot as usize)?.as_ref().map(|b| b.as_ref())
    }

    /// Frees without yielding the bytes (drop-on-floor for cancelled work).
    fn discard(&mut self, slot: u32) -> Option<u64> {
        let bytes = self.slots.get_mut(slot as usize)?.take()?;
        self.used -= bytes.len() as u64;
        self.free.push(slot);
        Some(bytes.len() as u64)
    }

}


// ── The engine ────────────────────────────────────────────────────────────



pub(crate) trait TierEngineGpuTierImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn configure(&self, cfg: TierConfig, shard_warmup: usize);
    #[allow(dead_code, clippy::all)]
    fn configured(&self) -> Option<TierConfig>;
    #[allow(dead_code, clippy::all)]
    fn imp_stamp(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn tick(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn stage_ram(&self, bytes: Box<[u8]>) -> u32;
    #[allow(dead_code, clippy::all)]
    fn take_ram(&self, slot: u32) -> Option<Box<[u8]>>;
    #[allow(dead_code, clippy::all)]
    fn imp_discard_ram(&self, ram_slot: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_discard_disk_export(&self, disk_slot: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_restage_ram(&self, prev: Option<u32>, bytes: &[u8]) -> u32;
    #[allow(dead_code, clippy::all)]
    fn imp_copy_ram_window(&self, slot: u32, rel: u64, out: &mut [u8]) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_copy_disk_window(&self, slot: u32, rel: u64, out: &mut [u8]) -> bool;
    #[allow(dead_code, clippy::all)]
    fn row_table(&self, column: ComponentId) -> Arc<Mutex<RowTierTable>>;
    #[allow(dead_code, clippy::all)]
    fn row_tables(&self) -> Vec<(ComponentId, Arc<Mutex<RowTierTable>>)>;
    #[cfg(test)]
#[allow(dead_code, clippy::all)]
    fn stage_ram_for_test(&self, bytes: Vec<u8>) -> u32;
    #[allow(dead_code, clippy::all)]
    fn imp_spill_ram_to_disk(&self, ram_slot: u32) -> (u32, u64);
    #[allow(dead_code, clippy::all)]
    fn imp_unspill_disk_to_ram(&self, disk_slot: u32) -> (u32, u64);
    #[allow(dead_code, clippy::all)]
    fn export_row_snapshot(&self, bytes: Vec<u8>) -> (u32, u64);
    #[allow(dead_code, clippy::all)]
    fn drop_row_export(&self, disk_slot: u32);
    #[allow(dead_code, clippy::all)]
    fn try_reserve_vram(&self, bytes: u64) -> Result<(), TierError>;
    #[allow(dead_code, clippy::all)]
    fn release_vram(&self, bytes: u64);
    #[allow(dead_code, clippy::all)]
    fn vram_used(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn ram_used(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn shard_of(target: &TierSelector) -> usize;
    #[allow(dead_code, clippy::all)]
    fn queue_transition(&self, t: PendingTransition);
    #[allow(dead_code, clippy::all)]
    fn queue_after_pending(&self, target: TierSelector, f: impl FnOnce(Option<Tier>) -> Option<PendingTransition>);
    #[allow(dead_code, clippy::all)]
    fn for_each_shard_batch(&self, f: impl FnMut(Vec<PendingTransition>));
    #[allow(dead_code, clippy::all)]
    fn open_fetch(&self, target: TierSelector) -> TierFetch;
    #[allow(dead_code, clippy::all)]
    fn mark_fetches_ready(&self, sel: &TierSelector);
    #[allow(dead_code, clippy::all)]
    fn claim_fetch(&self, fetch: &TierFetch) -> Result<TierSelector, TierError>;
    #[allow(dead_code, clippy::all)]
    fn texture_binding(&self, pool: &BufferKey) -> Option<Arc<TextureBinding>>;
    #[allow(dead_code, clippy::all)]
    fn bind_texture(&self, device: &wgpu::Device, spec: &MaterializationSpec, max_payload_bytes: Option<u64>) -> Result<(), TierError>;
}

impl TierEngineGpuTierImpl for TierEngine {
     fn new() -> Self {
        Self {
            config: RwLock::new(None),
            clock: AtomicU64::new(1),
            ram: Mutex::new(ByteArena::new()),
            disk: Mutex::new(ByteArena::new()),
            shards: std::array::from_fn(|_| Mutex::new(Vec::new())),
            fetches: Mutex::new(HashMap::new()),
            next_ticket: AtomicU64::new(1),
            textures: RwLock::new(HashMap::new()),
            vram_used: AtomicU64::new(0),
            ram_used_target: AtomicU64::new(0),
            rows: RwLock::new(HashMap::new()),
        }
    }

    /// Installs the one-time configuration. Reconfiguration REPLACES the
    /// budgets (documented escape hatch for consumers re-sizing mid-run);
    /// it never touches live entries.
     fn configure(&self, cfg: TierConfig, shard_warmup: usize) {
        *self.config.write().expect("tier config lock poisoned") = Some(cfg);
        for shard in &self.shards {
            shard.lock().expect("tier shard lock poisoned").reserve(shard_warmup);
        }
    }

     fn configured(&self) -> Option<TierConfig> {
        *self.config.read().expect("tier config lock poisoned")
    }

    /// Demand stamp — called on EVERY touch/write-path staging so LRU
    /// reflects true recency.
    #[inline]
     fn imp_stamp(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Freshness ticket for an outgoing intent (`seq`). Same clock as
    /// [`Self::stamp`] — strictly increasing, globally comparable.
    #[inline]
     fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    fn stage_ram(&self, bytes: Box<[u8]>) -> u32 {
        let mut ram = self.ram.lock().expect("tier ram arena poisoned");
        let slot = ram.put(bytes);
        self.ram_used_target.store(ram.used, Ordering::Relaxed);
        slot
    }

    fn take_ram(&self, slot: u32) -> Option<Box<[u8]>> {
        let mut ram = self.ram.lock().expect("tier ram arena poisoned");
        let out = ram.take(slot);
        self.ram_used_target.store(ram.used, Ordering::Relaxed);
        out
    }

    /// Drops a RAM staging slot outright — the fate of a freed allocation's
    /// staged copy (the allocation is gone; nobody can ever demand it).
     fn imp_discard_ram(&self, ram_slot: u32) {
        let mut ram = self.ram.lock().expect("tier ram arena poisoned");
        let _ = ram.discard(ram_slot);
        self.ram_used_target.store(ram.used, Ordering::Relaxed);
    }

    /// Drops a disk export outright (un-spill consumed it / record freed).
     fn imp_discard_disk_export(&self, disk_slot: u32) {
        let mut disk = self.disk.lock().expect("tier disk arena poisoned");
        let _ = disk.discard(disk_slot);
    }

    /// Write-path staging with box reuse: if `prev` names a live RAM slot
    /// whose physical capacity fits `bytes`, overwrite it in place — no
    /// allocation, which is what keeps steady-state pool rewrites
    /// allocation-free. Otherwise discard `prev` and put fresh. Returns the
    /// slot now holding (at least) `bytes`.
     fn imp_restage_ram(&self, prev: Option<u32>, bytes: &[u8]) -> u32 {
        let mut ram = self.ram.lock().expect("tier ram arena poisoned");
        if let Some(idx) = prev {
            if idx < ram.slots.len() as u32 {
                if let Some(Some(existing)) = ram.slots.get_mut(idx as usize) {
                    if existing.len() >= bytes.len() {
                        existing[..bytes.len()].copy_from_slice(bytes);
                        return idx;
                    }
                }
            }
            let _ = ram.discard(idx);
        }
        let out = ram.put(bytes.to_vec().into_boxed_slice());
        self.ram_used_target.store(ram.used, Ordering::Relaxed);
        out
    }

    /// Windowed copy out of RAM staging (payload-relative offset).
     fn imp_copy_ram_window(&self, slot: u32, rel: u64, out: &mut [u8]) -> bool {
        let ram = self.ram.lock().expect("tier ram arena poisoned");
        let Some(bytes) = ram.slot_slice(slot) else { return false };
        let start = rel as usize;
        let end = start + out.len();
        if end > bytes.len() {
            return false;
        }
        out.copy_from_slice(&bytes[start..end]);
        true
    }

    /// Windowed copy out of a DISK export (the spilled-staging read path).
     fn imp_copy_disk_window(&self, slot: u32, rel: u64, out: &mut [u8]) -> bool {
        let disk = self.disk.lock().expect("tier disk arena poisoned");
        let Some(bytes) = disk.slot_slice(slot) else { return false };
        let start = rel as usize;
        let end = start + out.len();
        if end > bytes.len() {
            return false;
        }
        out.copy_from_slice(&bytes[start..end]);
        true
    }

    /// `column`'s row-tier table, creating it if absent. The Arc lets the
    /// store hold the inner lock briefly while engine bookkeeping stays
    /// lock-free on this side.
     fn row_table(&self, column: ComponentId) -> Arc<Mutex<RowTierTable>> {
        {
            let rows = self.rows.read().expect("tier row-table map poisoned");
            if let Some(t) = rows.get(&column) {
                return Arc::clone(t);
            }
        }
        let mut rows = self.rows.write().expect("tier row-table map poisoned");
        rows.entry(column).or_insert_with(|| Arc::new(Mutex::new(RowTierTable::new()))).clone()
    }

     fn row_tables(&self) -> Vec<(ComponentId, Arc<Mutex<RowTierTable>>)> {
        self.rows.read().expect("tier row-table map poisoned").iter().map(|(&c, t)| (c, Arc::clone(t))).collect()
    }

    /// Test-only staging entry (production callers go through the pool
    /// write path's `restage_ram`).
    #[cfg(test)]
     fn stage_ram_for_test(&self, bytes: Vec<u8>) -> u32 {
        self.stage_ram(bytes.into_boxed_slice())
    }

     fn imp_spill_ram_to_disk(&self, ram_slot: u32) -> (u32, u64) {
        let bytes = self.take_ram(ram_slot).expect("spill of a live staging slot");
        let len = bytes.len() as u64;
        let mut disk = self.disk.lock().expect("tier disk arena poisoned");
        (disk.put(bytes), len)
    }

     fn imp_unspill_disk_to_ram(&self, disk_slot: u32) -> (u32, u64) {
        let bytes = {
            let mut disk = self.disk.lock().expect("tier disk arena poisoned");
            disk.take(disk_slot).expect("unspill of a live export slot")
        };
        let len = bytes.len() as u64;
        let slot = self.stage_ram(bytes);
        (slot, len)
    }

    /// Exports a fixed-size row's demotion-time snapshot into the disk
    /// arena (rows' RAM home — the shadow — stays where it is; the export
    /// preserves the value AS OF the spill against later mutations).
     fn export_row_snapshot(&self, bytes: Vec<u8>) -> (u32, u64) {
        let len = bytes.len() as u64;
        let mut disk = self.disk.lock().expect("tier disk arena poisoned");
        let slot = disk.put(bytes.into_boxed_slice());
        (slot, len)
    }

    /// Drops a row's disk export (un-spill consumed it).
     fn drop_row_export(&self, disk_slot: u32) {
        let mut disk = self.disk.lock().expect("tier disk arena poisoned");
        let _ = disk.discard(disk_slot);
    }

    /// Attempts to reserve `bytes` of VRAM headroom against the configured
    /// budget WITHOUT evicting anyone — the caller (store flush) layers LRU
    /// evacuation around retries of this.
     fn try_reserve_vram(&self, bytes: u64) -> Result<(), TierError> {
        let budget = self.configured().ok_or(TierError::NotConfigured)?.vram_budget_bytes;
        let mut cur = self.vram_used.load(Ordering::Relaxed);
        loop {
            if cur + bytes <= budget {
                match self.vram_used.compare_exchange_weak(
                    cur,
                    cur + bytes,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Ok(()),
                    Err(actual) => cur = actual,
                }
            } else {
                return Err(TierError::BudgetExhausted { needed: bytes, budget });
            }
        }
    }

     fn release_vram(&self, bytes: u64) {
        let prev = self.vram_used.fetch_sub(bytes, Ordering::Relaxed);
        debug_assert!(prev >= bytes, "vram accounting underflow");
    }

     fn vram_used(&self) -> u64 {
        self.vram_used.load(Ordering::Relaxed)
    }

     fn ram_used(&self) -> u64 {
        self.ram_used_target.load(Ordering::Relaxed)
    }

    fn shard_of(target: &TierSelector) -> usize {
        let mut h = target_hash_seed(target);
        h ^= h << 13;
        h ^= h >> 7;
        h ^= h << 17;
        (h % PENDING_SHARDS as u64) as usize
    }

     fn queue_transition(&self, t: PendingTransition) {
        let shard = &self.shards[Self::shard_of(&t.target)];
        shard.lock().expect("tier shard lock poisoned").push(t);
    }

    /// Queues the transition `f` decides on, with `target`'s shard locked:
    /// `f` receives the tier the newest queued absolute intent for `target`
    /// will set (`None` when there is none, or the newest is relative) and
    /// returns the transition to queue, if any. While the shard is locked no
    /// flush executes `target`'s intents, so state `f` reads is committed and
    /// cannot change under it: a relative verb (a release) reading the
    /// committed tier outside the lock could see it before another thread's
    /// flush commits an earlier intent, and a release that finds nothing to
    /// withdraw must still see the touch queued ahead of it.
     fn queue_after_pending(
        &self,
        target: TierSelector,
        f: impl FnOnce(Option<Tier>) -> Option<PendingTransition>,
    ) {
        let shard = &self.shards[Self::shard_of(&target)];
        let mut guard = shard.lock().expect("tier shard lock poisoned");
        let pending = guard
            .iter()
            .rev()
            .find(|t| t.target == target)
            .and_then(|t| match t.kind {
                TransitionKind::SetTo { tier, .. } => Some(tier),
                _ => None,
            });
        if let Some(t) = f(pending) {
            guard.push(t);
        }
    }

    /// Drains every shard, invoking `f` on each non-empty batch WHILE THE
    /// SHARD LOCK IS HELD. Holding through execution is load-bearing: it
    /// guarantees strict per-id FIFO across overlapping flushes (a later
    /// flush cannot drain and execute a shard's newer intents before an
    /// earlier flush finishes an older sibling), which is what makes
    /// absolute-target intents sound without per-record sequence tracking
    /// beyond the belt-and-braces seq filter. Lock order stays leaf-only:
    /// callbacks may take pool/class locks, never another shard's.
     fn for_each_shard_batch(&self, mut f: impl FnMut(Vec<PendingTransition>)) {
        for shard in &self.shards {
            let mut guard = shard.lock().expect("tier shard lock poisoned");
            if guard.is_empty() {
                continue;
            }
            // `drain`, not `mem::take`: taking would discard the shard
            // vector's CAPACITY every flush, turning steady-state pushes
            // back into reallocations (§8.1 violation). Draining keeps the
            // allocation resident and reusable.
            let batch: Vec<PendingTransition> = guard.drain(..).collect();
            f(batch);
        }
    }

     fn open_fetch(&self, target: TierSelector) -> TierFetch {
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        self.fetches
            .lock()
            .expect("tier fetch registry poisoned")
            .insert(ticket, FetchState::Queued { target });
        TierFetch { ticket }
    }

    /// Marks every fetch targeting `sel` ready (its un-spill executed).
     fn mark_fetches_ready(&self, sel: &TierSelector) {
        let mut fetches = self.fetches.lock().expect("tier fetch registry poisoned");
        for state in fetches.values_mut() {
            if let FetchState::Queued { target } = state {
                if target == sel {
                    *state = FetchState::Ready { target: *target };
                }
            }
        }
    }

    /// Exactly-once completion: `Queued` → [`TierError::NotYetReady`],
    /// `Ready` → consumed + Ok, `Consumed`/unknown → [`TierError::
    /// AlreadyCompleted`].
     fn claim_fetch(&self, fetch: &TierFetch) -> Result<TierSelector, TierError> {
        let mut fetches = self.fetches.lock().expect("tier fetch registry poisoned");
        match fetches.get_mut(&fetch.ticket) {
            Some(FetchState::Queued { .. }) => Err(TierError::NotYetReady),
            Some(state @ FetchState::Ready { .. }) => {
                let FetchState::Ready { target } = std::mem::replace(state, FetchState::Consumed) else {
                    unreachable!("matched Ready arm above")
                };
                Ok(target)
            }
            Some(FetchState::Consumed) | None => Err(TierError::AlreadyCompleted),
        }
    }

     fn texture_binding(&self, pool: &BufferKey) -> Option<Arc<TextureBinding>> {
        self.textures.read().expect("tier textures lock poisoned").get(pool).cloned()
    }

    /// Validates and installs one binding, creating the SceneDB-owned
    /// texture. Loud on inconsistent geometry (see [`MaterializationSpec`]).
     fn bind_texture(
        &self,
        device: &wgpu::Device,
        spec: &MaterializationSpec,
        max_payload_bytes: Option<u64>,
    ) -> Result<(), TierError> {
        if spec.format.block_dimensions() != (1, 1) {
            // Same scope line TextureStore draws — see its register() doc.
            return Err(TierError::ReadUnsupported);
        }
        let block_size = spec
            .format
            .block_copy_size(None)
            .ok_or(TierError::ReadUnsupported)?;
        let bpr = block_size as u64 * spec.width as u64;
        const ROW_ALIGN: u64 = 256; // == wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
        if bpr & (ROW_ALIGN - 1) != 0 {
            // `write_texture`'s own hard requirement — reject the binding at
            // configure time (loud) rather than panicking mid-flight later.
            return Err(TierError::LengthMismatch { expected: bpr.next_multiple_of(ROW_ALIGN), provided: bpr });
        }
        let total = bpr * spec.height as u64;
        if let Some(maxb) = max_payload_bytes {
            if total != maxb {
                return Err(TierError::ReadUnsupported);
            }
        }
        let _vram_owner = super::vram::owner();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scenedb-tier-materialization"),
            size: wgpu::Extent3d { width: spec.width, height: spec.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: spec.format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let binding = TextureBinding {
            texture,
            width: spec.width,
            height: spec.height,
            bytes_per_texel_row: bpr,
        };
        self.textures
            .write()
            .expect("tier textures lock poisoned")
            .insert(spec.source_pool, Arc::new(binding));
        Ok(())
    }

}

pub(crate) const API_GPU_TIER_TIERENGINE: pulsar_scenedb::gpu::tier::TierEngineGpuTierFns = pulsar_scenedb::gpu::tier::TierEngineGpuTierFns {
    stamp: <TierEngine as TierEngineGpuTierImpl>::imp_stamp,
    discard_ram: <TierEngine as TierEngineGpuTierImpl>::imp_discard_ram,
    discard_disk_export: <TierEngine as TierEngineGpuTierImpl>::imp_discard_disk_export,
    restage_ram: <TierEngine as TierEngineGpuTierImpl>::imp_restage_ram,
    copy_ram_window: <TierEngine as TierEngineGpuTierImpl>::imp_copy_ram_window,
    copy_disk_window: <TierEngine as TierEngineGpuTierImpl>::imp_copy_disk_window,
    spill_ram_to_disk: <TierEngine as TierEngineGpuTierImpl>::imp_spill_ram_to_disk,
    unspill_disk_to_ram: <TierEngine as TierEngineGpuTierImpl>::imp_unspill_disk_to_ram,
};


/// Cheap deterministic seed for shard selection — mixes the selector's
/// discriminant + payload words directly (no HashMap dependency; the same
/// FxHash-style finalizer [`TierEngine::shard_of`] applies).
fn target_hash_seed(t: &TierSelector) -> u64 {
    fn mix_str(s: &str) -> u64 {
        let mut h = 0xcbf29ce484222325;
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
    match *t {
        TierSelector::Interned { pool, id } => {
            0x1000 ^ (mix_str(pool.as_str()) ^ ((id.0 as u64).wrapping_mul(0x9E3779B97F4A7C15)))
        }
        TierSelector::PoolSlot { pool, handle } => {
            0x2000 ^ (mix_str(pool.as_str()) ^ (handle.offset as u64).wrapping_mul(0xBF58476D1CE4E5B9))
        }
        TierSelector::Row { column, row } => {
            0x4000 ^ ((column.0 as u64).wrapping_mul(0x94D049BB133111EB) ^ row as u64)
        }
    }
}

/// Builds the rank-unit plan for one promotion flight: registered layout if
/// the payload type has one, atomic default otherwise. Shared by pool and
/// row executors.
pub(crate) fn flight_plan(payload_type: TypeId, payload_bytes: u64) -> Vec<RankUnit> {
    execution_plan(payload_type, payload_bytes)
}

// ── Audit vocabulary + class seams ────────────────────────────────────────





/// A pool-slot/row LRU candidate harvested during budget reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VictimCandidate {
    pub last_use: u64,
    pub vram_bytes: u64,
    /// Identity of the eviction callback — resolved by the store (which
    /// owns the class registries), never by the engine.
    pub class: VictimClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VictimClass {
    PoolSlot { pool: BufferKey, offset: u64 },
    Row { column: ComponentId, row: u32 },
}








#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_ladder_orders_disk_ram_vram() {
        assert!(Tier::Disk < Tier::Ram && Tier::Ram < Tier::Vram);
        assert_eq!(Tier::Vram.lower(), Some(Tier::Ram));
        assert_eq!(Tier::Ram.lower(), Some(Tier::Disk));
        assert_eq!(Tier::Disk.lower(), None);
        assert_eq!(Tier::from_u8(Tier::Vram.as_u8()), Some(Tier::Vram));
        assert_eq!(Tier::from_u8(9), None);
    }

    #[test]
    fn arenas_put_take_recycle_slots_and_account_bytes() {
        let mut arena = ByteArena::new();
        let a = arena.put(vec![1u8; 100].into_boxed_slice());
        let b = arena.put(vec![2u8; 50].into_boxed_slice());
        assert_eq!(arena.used, 150);
        let got = arena.take(a).unwrap();
        assert_eq!(arena.used, 50);
        let c = arena.put(vec![3u8; 100].into_boxed_slice());
        assert_eq!(c, a, "recycled slot index");
        assert_eq!(got.len(), 100);
        assert!(arena.take(b).is_some());
        assert_eq!(arena.used, 100, "only c's bytes remain");
        assert!(arena.take(c).is_some());
        assert_eq!(arena.used, 0);
    }

    #[test]
    fn fetch_completion_is_exactly_once() {
        let engine = TierEngine::new();
        let sel = TierSelector::Row { column: ComponentId(7), row: 3 };
        let f = engine.open_fetch(sel);
        assert_eq!(engine.claim_fetch(&f), Err(TierError::NotYetReady), "queued ≠ ready");
        engine.mark_fetches_ready(&sel);
        // A DIFFERENT selector's fetch must not be marked by this one's.
        let other_sel = TierSelector::Row { column: ComponentId(7), row: 4 };
        let f_other = engine.open_fetch(other_sel);
        engine.mark_fetches_ready(&other_sel);
        assert!(engine.claim_fetch(&f).is_ok(), "matching selector becomes completable");
        assert_eq!(engine.claim_fetch(&f), Err(TierError::AlreadyCompleted), "double completion impossible");
        assert!(
            engine.claim_fetch(&f_other).is_ok(),
            "second fetch unaffected by the first's consumption"
        );
        let f2 = engine.open_fetch(sel);
        assert_eq!(engine.claim_fetch(&f2), Err(TierError::NotYetReady));
    }

    #[test]
    fn transitions_shard_deterministically_and_drain_in_shard_order() {
        let engine = TierEngine::new();
        let mk = |row| PendingTransition {
            target: TierSelector::Row { column: ComponentId(1), row },
            kind: TransitionKind::Demote(DemoteExtent::All),
            seq: 0,
        };
        engine.queue_transition(mk(1));
        engine.queue_transition(mk(2));
        engine.queue_transition(mk(3));
        let mut rows: Vec<u32> = Vec::new();
        engine.for_each_shard_batch(|batch| {
            for t in batch {
                match t.target {
                    TierSelector::Row { row, .. } => rows.push(row),
                    _ => unreachable!(),
                }
            }
        });
        rows.sort_unstable();
        assert_eq!(rows, vec![1, 2, 3]);
        let mut seen_again = false;
        engine.for_each_shard_batch(|_| seen_again = true);
        assert!(!seen_again, "batch walk empties every shard");
    }

    #[test]
    fn vram_reservation_is_cas_exact_and_releases_cleanly() {
        let engine = TierEngine::new();
        engine.configure(TierConfig { vram_budget_bytes: 100, ram_budget_bytes: 100 }, 4);
        engine.try_reserve_vram(60).unwrap();
        assert!(matches!(
            engine.try_reserve_vram(41),
            Err(TierError::BudgetExhausted { needed: 41, budget: 100 })
        ));
        engine.try_reserve_vram(40).unwrap(); // exactly fills the budget
        engine.release_vram(100);
        assert_eq!(engine.vram_used(), 0);
    }

    #[test]
    fn spill_moves_boxes_between_arenas_without_growing_total_memory_twice() {
        let engine = TierEngine::new();
        let slot = engine.stage_ram_for_test(vec![9u8; 32]);
        assert_eq!(engine.ram_used(), 32);
        let (disk_slot, len) = engine.spill_ram_to_disk(slot);
        assert_eq!(len, 32);
        assert_eq!(engine.ram_used(), 0, "spill MOVES ownership, RAM account drops");
        let (back, len2) = engine.unspill_disk_to_ram(disk_slot);
        assert_eq!(len2, 32);
        let mut out = [0u8; 32];
        assert!(engine.copy_ram_window(back, 0, &mut out));
        assert!(out.iter().all(|&b| b == 9));
    }
}
