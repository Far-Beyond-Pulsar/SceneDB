//! `ComponentId`-addressable growable GPU columns, for `#[gpu]` fields
//! mirrored through [`crate::gpu::world_mirror`] — `World`'s entity count has
//! no ceiling, so a buffer registered at a fixed capacity (`SceneBuffer<T>`,
//! via [`super::SceneGpuStore::register_gpu_buffer`]) is a guaranteed
//! eventual panic for long-running or entity-heavy worlds. This module gives
//! that registration path a growable alternative built on
//! [`super::DynamicGpuBuffer`]'s grow-and-copy mechanics.
//!
//! Cell-mirrored `#[gpu]` columns (the `CellStorage`/`Handle` path) are
//! unaffected — `RegionPool`-based cells are already capacity-planned
//! deliberately, and keep using [`super::SceneGpuStore::register_gpu_buffer`]
//! exactly as before. This is additive, scoped to World-mirrored columns.
#![allow(unused_imports)]
use crate::gpu::dynamic_buffer::CapacityError;
use crate::gpu::dynamic_buffer::DynamicGpuBuffer;
use crate::page::Pod;
use std::any::Any;
use std::sync::Arc;
use std::sync::RwLock;

/// Type-erased counterpart to [`super::GpuBufferDispatch`] for growable
/// columns. A separate trait, not an extension of `GpuBufferDispatch`,
/// because `GpuBufferDispatch::buffer(&self) -> &wgpu::Buffer` returns a
/// bare reference tied to `&self`'s lifetime — impossible to implement
/// soundly once the buffer lives behind an `RwLock` (there is no live
/// buffer to hand out a reference to without holding the lock guard, which
/// the trait signature has nowhere to put). [`Self::with_buffer`] is the
/// lock-safe replacement: it hands the current buffer to a closure for the
/// duration of one call, never leaking a guard past that.
pub trait GrowableGpuBufferDispatch: Send + Sync {
    /// Grows if necessary (see [`GrowableSceneBuffer::write_row_growing`])
    /// then writes. `data`'s length must be a multiple of the element size;
    /// mismatches are a logic error in the caller (the derive-generated
    /// dispatch always passes exactly one element's worth), asserted rather
    /// than silently truncated or padded.
    fn write_row_growing(&self, queue: &wgpu::Queue, row: u32, data: &[u8]) -> Result<(), CapacityError>;

    fn epoch(&self) -> u64;
    fn capacity(&self) -> u32;
    fn element_size(&self) -> usize;

    /// Grows to at least `capacity` right now, ahead of any write that
    /// would otherwise trigger it lazily — see
    /// [`super::DynamicGpuBuffer::reserve`]'s doc for the intent this
    /// exists to support (moving a known-size batch's reallocation cost off
    /// the per-insert critical path).
    fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError>;

    /// Shrinks to the smallest capacity that still covers `highest_live_row`
    /// (plus `slack_factor` headroom) — see
    /// [`super::DynamicGpuBuffer::shrink_to_fit`]'s doc.
    fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool;

    /// Runs `f` against the buffer's current `wgpu::Buffer` — the lock-safe
    /// way to reach it for e.g. bind group construction. Do not attempt to
    /// stash the `&wgpu::Buffer` past this call; a concurrent growth on
    /// another handle to the same registration is exactly the case this
    /// exists to make safe, and a stashed reference would defeat that.
    fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer));

    fn as_any(&self) -> &dyn Any;
}

/// Growable, `ComponentId`-addressable counterpart to [`super::SceneBuffer`],
/// for `#[gpu]` columns registered through [`super::SceneGpuStore::register_growable_gpu_buffer`].
///
/// Shares [`DynamicGpuBuffer`]'s grow-and-copy mechanics (that's the
/// non-`ComponentId`-addressable version of the same idea, for pipeline-owned
/// data — see its module docs for the boundary between the two use cases)
/// rather than reimplementing them; this type only adds the `RwLock` needed
/// to grow safely behind a `&self`-only trait method (see
/// [`GrowableGpuBufferDispatch`]'s doc for why that's required), and the
/// device handle growth itself needs (`write_rows_raw`-style methods only
/// receive a `&wgpu::Queue`, not a `&wgpu::Device`, so this type keeps its
/// own).
pub struct GrowableSceneBuffer<T: Pod> {
    #[doc(hidden)] pub device: Arc<wgpu::Device>,
    #[doc(hidden)] pub inner: RwLock<DynamicGpuBuffer<T>>,
}

impl<T: Pod + Send + Sync + 'static> GrowableSceneBuffer<T> {
    pub fn new(device: Arc<wgpu::Device>, label: &str, initial_capacity: u32, max_capacity: Option<u32>) -> Self {
        let mut buf = DynamicGpuBuffer::new(&device, label, initial_capacity);
        if let Some(max) = max_capacity {
            buf = buf.with_max_capacity(max);
        }
        Self { device, inner: RwLock::new(buf) }
    }

    /// Grows if `row` doesn't fit the current capacity, then writes one
    /// element at `row`. Double-checked: a cheap read-lock capacity check
    /// first (the common case — no growth needed, matching
    /// `DynamicGpuBuffer::write`'s own `&self` cost exactly), escalating to
    /// the write lock only when growth is actually required, and re-checking
    /// capacity under the write lock in case another writer grew it first
    /// (the classic double-checked-locking shape — avoids two concurrent
    /// writers both reallocating for the same shortfall).
    pub fn write_row_growing(&self, queue: &wgpu::Queue, row: u32, data: &[T]) -> Result<(), CapacityError> {
        let min_capacity = row.saturating_add(data.len() as u32);
        {
            let guard = self.inner.read().expect("GrowableSceneBuffer lock poisoned");
            if min_capacity <= guard.capacity() {
                guard.write(queue, row, data);
                return Ok(());
            }
        }
        let mut guard = self.inner.write().expect("GrowableSceneBuffer lock poisoned");
        if min_capacity > guard.capacity() {
            guard.ensure_capacity(&self.device, queue, min_capacity)?;
        }
        guard.write(queue, row, data);
        Ok(())
    }

    pub fn epoch(&self) -> u64 {
        self.inner.read().expect("GrowableSceneBuffer lock poisoned").epoch()
    }

    pub fn capacity(&self) -> u32 {
        self.inner.read().expect("GrowableSceneBuffer lock poisoned").capacity()
    }

    pub fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        let guard = self.inner.read().expect("GrowableSceneBuffer lock poisoned");
        f(guard.buffer());
    }

    /// See [`GrowableGpuBufferDispatch::reserve`].
    pub fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError> {
        let mut guard = self.inner.write().expect("GrowableSceneBuffer lock poisoned");
        guard.reserve(&self.device, queue, capacity)
    }

    /// See [`GrowableGpuBufferDispatch::shrink_to_fit`].
    pub fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool {
        let mut guard = self.inner.write().expect("GrowableSceneBuffer lock poisoned");
        guard.shrink_to_fit(&self.device, queue, highest_live_row, slack_factor)
    }
}

impl<T: Pod + Send + Sync + 'static> GrowableGpuBufferDispatch for GrowableSceneBuffer<T> {
    #[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: a safe method casts `&[u8]` to `&[T]` without checking alignment")]
    fn write_row_growing(&self, queue: &wgpu::Queue, row: u32, data: &[u8]) -> Result<(), CapacityError> {
        assert_eq!(
            data.len() % std::mem::size_of::<T>(),
            0,
            "byte slice length not a multiple of element size"
        );
        let typed: &[T] = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const T, data.len() / std::mem::size_of::<T>())
        };
        GrowableSceneBuffer::write_row_growing(self, queue, row, typed)
    }

    fn epoch(&self) -> u64 {
        GrowableSceneBuffer::epoch(self)
    }

    fn capacity(&self) -> u32 {
        GrowableSceneBuffer::capacity(self)
    }

    fn element_size(&self) -> usize {
        std::mem::size_of::<T>()
    }

    fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError> {
        GrowableSceneBuffer::reserve(self, queue, capacity)
    }

    fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool {
        GrowableSceneBuffer::shrink_to_fit(self, queue, highest_live_row, slack_factor)
    }

    fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        GrowableSceneBuffer::with_buffer(self, f)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
