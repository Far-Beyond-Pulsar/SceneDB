//! Segment-layout registry for tiered payloads (SceneDB#61 §3): the
//! "arbitrary-POD answer" to *which parts of a value move together* between
//! Disk/RAM/VRAM. A consumer whose payload has internal structure worth
//! streaming separately (think: coarse-then-fine byte regions of one asset —
//! named here only to motivate; see non-goals) registers ONE layout per
//! payload TYPE; everyone else gets the default and needs nothing.
//!
//! # Contract
//!
//! - **Default = atomic tiering**: an unregistered payload type tiers as ONE
//!   implicit segment covering the entire value at one rank. Works for every
//!   POD type with ZERO declarations — this is the zero-ceremony path, and
//!   it is the only path anything in this crate exercises unless a consumer
//!   explicitly registers a layout.
//! - **Opt-in layout**: [`register_segment_layout::<T>`] attaches an ordered
//!   segment list `[(offset, len, rank)]` to `T`'s [`TypeId`]. Offsets/lens
//!   are BYTE ranges within one logical payload's byte span; `rank` is an
//!   OPAQUE integer whose only meaning is total order. This crate never
//!   interprets a rank beyond sorting it.
//! - **Prefix-complete invariant**: residency through rank `k` implies every
//!   segment of rank ≤ `k` is resident. Promotion executes ranks in
//!   ASCENDING order regardless of the order requests arrived in; demotion
//!   executes in DESCENDING (reverse-rank) order; budget admission is
//!   evaluated PER RANK UNIT before that unit's commit, so a declined unit
//!   leaves the prefix below it intact and complete — never a hole.
//! - **Clamping**: a layout registered for a payload TYPE also sees
//!   variable-length payloads typed by that element. A segment extending
//!   past a concrete payload's actual byte span is CLAMPED (possibly to
//!   empty); empty-clamped rank units are skipped entirely — they cost zero
//!   bytes and never break the prefix property. Layouts should be authored
//!   against realistic payload sizes; clamping is a safety net, not a
//!   feature.
//! - **Loud validation**: overlapping segments (two segments claiming the
//!   same byte — admission math would double-count) and zero-length segments
//!   are rejected at registration with [`LayoutError`], not silently
//!   tolerated. Duplicate ranks are LEGAL: two segments sharing a rank form
//!   one admission/demotion unit (they always move together).
//!
//! # Cost model
//!
//! Registration is O(seg log seg) (validation sort), paid once per type at
//! consumer setup. Building an execution plan for one promotion flight is
//! O(seg log seg) (sort unique ranks + clamp), paid ONCE when the flight is
//! queued at a flush boundary — never on the per-frame write/touch hot path.
//! The atomic default builds a one-unit plan with zero registry traffic
//! (one `HashMap` miss).
//!
//! # What is NOT covered (deliberately)
//!
//! No format parsing of any kind — this module never looks inside a payload;
//! offsets/lens/ranks arrive pre-computed from whoever registers them. No
//! "mip" concept, no texture/layout/rendering concepts — ranks and ranges
//! only (SceneDB#61's hard constraint). No per-element repetition semantics:
//! a layout applies to the WHOLE payload byte span (clamped); authoring one
//! layout per element of a `Vec<T>` is a downstream concern this crate
//! deliberately does not model. No persistence: registrations live for the
//! process lifetime (`Arc`-shared, immutable once set).

#![allow(unused_imports)]
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::RwLock;
use std::any::TypeId;

/// One segment of a payload's byte span: `len` bytes starting at byte
/// `offset`, admitted/demoted as part of rank-unit `rank`. See the module
/// doc for the full contract; `rank` is opaque here — total order only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub offset: u64,
    pub len: u64,
    pub rank: u32,
}

impl Segment {
    pub const fn new(offset: u64, len: u64, rank: u32) -> Self {
        Self { offset, len, rank }
    }
}

/// Registration-time validation failure — loud by design (see module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    /// A segment declared `len == 0` — dead weight that could only ever be
    /// clamped away; declare fewer segments instead.
    ZeroLengthSegment,
    /// Two segments overlap in the payload's byte span — per-rank admission
    /// math would account shared bytes twice.
    OverlappingSegments,
    /// Re-registering a type whose existing layout differs from the new one.
    /// Identical re-registration is tolerated (idempotent), matching how
    /// every other registration path in this crate treats "already
    /// registered with compatible contents".
    ConflictingLayout,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct LayoutErrorDisplayFns via (crate::boundary::api().gpu_tier_layout_layouterror_display);
    impl LayoutError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
    }
}

impl std::error::Error for LayoutError {}

/// Validates `segments` and attaches them as `T`'s payload layout. Idempotent
/// when re-registering byte-identical contents (see [`LayoutError::
/// ConflictingLayout`]); otherwise replaces nothing and errors loudly.
///
/// There is no unregister API on purpose: layouts are process-lifetime
/// facts, exactly like the inventory-submitted registrations elsewhere in
/// this crate. Tests that need a fresh slate use fresh types (new `TypeId`).
pub fn register_segment_layout<T: 'static>(segments: &[Segment]) -> Result<(), LayoutError> {
    let arc: Arc<[Segment]> = segments.into();
    validate(&arc)?;
    let mut reg = registry().write().expect("segment-layout registry lock poisoned");
    match reg.get(&TypeId::of::<T>()) {
        // Idempotent identical re-registration (same reason
        // `register_gpu_columns_growable` may be called repeatedly).
        Some(existing) if **existing == *arc => Ok(()),
        Some(_) => Err(LayoutError::ConflictingLayout),
        None => {
            reg.insert(TypeId::of::<T>(), arc);
            Ok(())
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuTierLayoutFreeFns via (crate::boundary::api().gpu_tier_layout_free);
    free {
        /// The registry: payload `TypeId` -> validated, rank-sorted segments.
        /// Runtime-`RwLock`-guarded like `SceneGpuStore`'s owner maps — registration
        /// is startup-time churn; the read side sits behind every promotion flight.
        /// `Arc<[Segment]>` so readers clone a cheap handle, never the contents.
        #[doc(hidden)]
        pub fn registry() -> &'static RwLock<HashMap<TypeId, Arc<[Segment]>>>;
        /// Registers a layout against a `TypeId` resolved at runtime — for callers
        /// holding the payload type only as type-erased metadata (e.g. a var-len
        /// pool registering against its ELEMENT type without naming it statically).
        /// Same validation and idempotence contract as [`register_segment_layout`].
        pub fn register_segment_layout_for_type(ty: TypeId, segments: &[Segment]) -> Result<(), LayoutError>;
        #[doc(hidden)]
        pub fn validate(segments: &[Segment]) -> Result<(), LayoutError>;
    }
}
