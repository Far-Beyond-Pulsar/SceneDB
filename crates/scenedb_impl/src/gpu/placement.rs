//! Placement annotations for `#[gpu]` var-len fields: the vocabulary that
//! tells the derive WHERE a cache/dedup boundary sits inside a field's type
//! signature, and what the GPU-side reference for it looks like.
//!
//! - [`GpuHeavy<T>`] marks the boundary itself. The real resource lives
//!   behind an interned store keyed by content identity; only the
//!   lightweight reference occupies this position in the CPU column.
//!   `repr(transparent)` over a `Pod` `T` makes a
//!   `Vec<GpuHeavy<H>>`'s bytes byte-for-byte a `[H]` — which is what lets
//!   the derive-generated mirror write such a field with ZERO per-element
//!   work and ZERO allocation (a pointer cast to `&[H]`, nothing more).
//! - [`GpuRef`] is what an optional position requires of its handle:
//!   `Option<GpuHeavy<H>>` lowers to a chain of `H` where absence is
//!   [`GpuRef::NULL`] — stored in place, never aliased, never skipped.
//! - [`structural_content_id`] gives a Heavy-placement field WITHOUT an
//!   explicit `content_id = "sibling"` declaration a deterministic fallback
//!   identity: a byte-fold over the row's own reference list, so two rows
//!   holding identical reference lists share one interned allocation.
//!
//! # Performance contract
//!
//! All of this is O(n) in the row's own element count — the same order as
//! the GPU upload every mirror write performs anyway — and the dominant
//! shapes allocate nothing: bare `Vec<GpuHeavy<H>>` writes reinterpret the
//! existing buffer in place; only `Option`/`Result` positions build a mapped
//! copy (one small allocation per edit-driven write, never per frame).

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::placement::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::handle_ledger::HandleId;
use crate::page::Pod;




















