//! A plain, row-count-agnostic growable SSBO — no `ComponentId`, no
//! `Entity`, no dirty-tracking, no region/cell concept. For pipeline-owned
//! GPU data whose length is decided by a compute pass each frame
//! (visibility lists, compacted indices, indirect draw args) rather than by
//! `World`'s entity count — see the "GPU-native fields on World entities"
//! README section for the full boundary this type exists to formalize:
//! that class of data is explicitly **not** what `#[gpu]` component fields
//! (`gpu::world_mirror`) are for, and previously had no supported home in
//! this crate at all, forcing every consumer to hand-roll their own growable
//! buffer (e.g. Helio's own `GrowableBuffer<T>`, built with no relationship
//! to this crate).
//!
//! A separate, `ComponentId`-addressable growable column type for
//! World-mirrored `#[gpu]` fields (tracked upstream) is expected to share
//! this type's grow-and-copy mechanics rather than reimplementing them — the
//! two differ only in whether they're reachable through `SceneGpuStore` by
//! type, not in how they grow.
#![allow(unused_imports)]
use crate::page::Pod;
use std::marker::PhantomData;

/// Returned by [`DynamicGpuBuffer::ensure_capacity`] when growing to cover
/// `requested` would exceed the buffer's configured `max_capacity` — a real,
/// intentional ceiling (e.g. a hard VRAM budget), not a silent truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityError {
    pub requested: u32,
    pub max: u32,
}

impl std::fmt::Display for CapacityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct CapacityErrorDisplayFns via (crate::boundary::api().gpu_dynamic_buffer_capacityerror_display);
    impl CapacityError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
    }
}

impl std::error::Error for CapacityError {}

/// The element-count alignment that guarantees a `T`-element index's BYTE
/// address (`index * size_of::<T>()`) is always a multiple of
/// `wgpu::COPY_BUFFER_ALIGNMENT` (4) — e.g. 4 for a 1-byte `T`, 2 for a
/// 2-byte `T`, 1 (no constraint at all) for any `T` whose own size is
/// already a multiple of 4, which covers every `#[gpu]` field type that
/// existed before `T` was allowed to be an arbitrary `Copy` type.
///
/// Exists because `wgpu::Queue::write_buffer` requires BOTH the destination
/// offset and the byte length of every write to be 4-byte aligned, and
/// `pulsar_world_registry::GpuRepr<T>` deliberately supports `T` smaller
/// than 4 bytes (`bool`) or whose size doesn't evenly divide 4. Padding the
/// WRITE SIZE alone ([`DynamicGpuBuffer::write_padded`]) only helps once
/// every row/allocation already starts on a 4-byte boundary — this is the
/// piece that guarantees that. [`super::var_len_pool::VarLenGpuPool`] is
/// the one caller that needs it, allocating every row's element count
/// rounded up to a multiple of this value.
#[doc(hidden)] pub fn elem_align<T>() -> u64 {
    let size = std::mem::size_of::<T>().max(1) as u64;
    4 / gcd(size, 4)
}

/// A buffer doubles until it is this large and grows by a quarter from there,
/// so a large one (a mesh pool reaches gigabytes) holds at most a quarter
/// more than was asked of it.
const DOUBLE_UNTIL_BYTES: u64 = 64 << 20;

/// The capacity a buffer of `capacity` rows grows to so that it holds
/// `min_capacity`, kept a multiple of [`elem_align`].
#[doc(hidden)] pub fn grown_capacity<T>(capacity: u32, min_capacity: u32) -> u32 {
    let double_until = DOUBLE_UNTIL_BYTES / std::mem::size_of::<T>().max(1) as u64;
    let mut grown = u64::from(capacity.max(1));
    while grown < u64::from(min_capacity) {
        grown += if grown < double_until { grown } else { (grown / 4).max(1) };
    }
    grown
        .next_multiple_of(elem_align::<T>())
        .min(u64::from(u32::MAX)) as u32
}

/// Growable counterpart to [`super::SceneBuffer`], for callers whose
/// required row count isn't known ahead of time and isn't tied to any
/// `Entity`/`ComponentId`. Grows on demand ([`grown_capacity`], capped by an
/// optional `max_capacity`), GPU-to-GPU copying existing contents on every
/// reallocation.
///
/// The buffer's `wgpu::Buffer` **identity changes** on reallocation — any
/// bind group built against `buffer()` before a growth becomes stale. Who
/// keeps bind groups is told ([`super::on_buffer_replaced`]).
/// [`Self::epoch`] exists specifically so callers holding such bind groups
/// can detect this cheaply (compare against a cached value each frame)
/// instead of re-querying `buffer()` and comparing pointers, or rebuilding
/// bind groups unconditionally every frame.
pub struct DynamicGpuBuffer<T: Pod> {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub capacity: u32,
    #[doc(hidden)] pub max_capacity: Option<u32>,
    #[doc(hidden)] pub epoch: u64,
    #[doc(hidden)] pub label: String,
    /// Usage flags every (re)allocation is created with, always implicitly
    /// carrying `COPY_DST | COPY_SRC` (load-bearing for `write`/grow-copy —
    /// not caller-configurable). Defaults to `STORAGE` via [`Self::new`],
    /// matching every existing caller's behavior exactly; override with
    /// [`Self::with_usage`] for buffers bound a different way (e.g. a
    /// fixed-function `VERTEX`/`INDEX` buffer that has no need to also be
    /// `STORAGE`-bindable).
    #[doc(hidden)] pub usage: wgpu::BufferUsages,
    #[doc(hidden)] pub _elem: PhantomData<T>,
}

impl<T: Pod> DynamicGpuBuffer<T> {
    pub fn new(device: &wgpu::Device, label: &str, initial_capacity: u32) -> Self {
        Self::new_with_usage(device, label, initial_capacity, wgpu::BufferUsages::STORAGE)
    }

    /// Same as [`Self::new`], but with an explicit base usage instead of the
    /// default `STORAGE` — e.g. `VERTEX`/`INDEX` for a buffer that's only
    /// ever bound through the fixed-function vertex/index pipeline stages,
    /// not read by a shader as a storage buffer. `COPY_DST | COPY_SRC` are
    /// always added on top (grow-and-copy and `write` depend on them
    /// unconditionally); no need to include them here.
    pub fn new_with_usage(
        device: &wgpu::Device,
        label: &str,
        initial_capacity: u32,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let buf = Self::alloc(device, label, initial_capacity, usage);
        Self {
            buf,
            capacity: initial_capacity,
            max_capacity: None,
            epoch: 0,
            label: label.to_string(),
            usage,
            _elem: PhantomData,
        }
    }

    /// Sets a hard ceiling `ensure_capacity` will never grow past — growth
    /// requests beyond it fail with [`CapacityError`] instead of silently
    /// clamping (a caller that hits this needs to know, not get a
    /// mysteriously undersized buffer).
    pub fn with_max_capacity(mut self, max_capacity: u32) -> Self {
        self.max_capacity = Some(max_capacity);
        self
    }

    #[doc(hidden)] pub fn alloc(device: &wgpu::Device, label: &str, capacity: u32, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let _vram_owner = super::vram::owner();
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity as u64 * std::mem::size_of::<T>() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Ensures `capacity() >= min_capacity`, growing in the steps of
    /// [`grown_capacity`] and GPU-to-GPU copying the buffer's existing
    /// contents into the new allocation if a reallocation is needed.
    ///
    /// Returns `Ok(true)` if a reallocation happened (bumping [`Self::epoch`]),
    /// `Ok(false)` if the existing capacity already sufficed, and
    /// `Err(CapacityError)` if `min_capacity` exceeds the *effective* ceiling
    /// — the smaller of a configured [`Self::with_max_capacity`] and the
    /// device's own `Limits::max_buffer_size` — in the error case the
    /// buffer is left completely unchanged (no partial growth).
    ///
    /// The device-limit half of that ceiling exists because, without it,
    /// growth would keep stepping past what the device can actually
    /// allocate and `device.create_buffer` would reject the request via a
    /// `wgpu` *validation-error panic* — not a catchable `Result` at all.
    /// Confirmed reachable in practice, not a theoretical concern: a
    /// 256-byte packed row hits the default 256 MiB `max_buffer_size` at
    /// 1,048,576 rows in one buffer (Helio#211's benchmark harness). This
    /// check converts that hard panic into the same `CapacityError` an
    /// explicit `max_capacity` ceiling already produces — callers that
    /// already handle `CapacityError` (including
    /// `gpu::world_mirror::write_gpu_columns_at_row`'s panic-with-context
    /// path for World-mirrored columns) get a clearer, SceneDB-authored
    /// error instead of an opaque `wgpu` one, even when they never set an
    /// explicit `max_capacity` at all.
    pub fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        min_capacity: u32,
    ) -> Result<bool, CapacityError> {
        self.ensure_capacity_expecting(device, queue, min_capacity, 0)
    }

    /// [`Self::ensure_capacity`] for a caller that knows what comes next: a
    /// growth goes straight to `expected` rows when that is more than
    /// `min_capacity` (within the ceiling), rather than there in steps that
    /// each copy the buffer.
    #[doc(hidden)] pub fn ensure_capacity_expecting(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        min_capacity: u32,
        expected: u32,
    ) -> Result<bool, CapacityError> {
        if min_capacity <= self.capacity {
            return Ok(false);
        }
        // Clamp before narrowing: on GPUs with a huge `max_buffer_size` the row
        // count can reach 2^32, which a bare `as u32` wraps to 0 (spurious
        // `CapacityError { max: 0 }` on the very first allocation).
        let device_limit_rows = (device.limits().max_buffer_size
            / std::mem::size_of::<T>().max(1) as u64)
            .min(u32::MAX as u64) as u32;
        let effective_max = match self.max_capacity {
            Some(max) => max.min(device_limit_rows),
            None => device_limit_rows,
        };
        if min_capacity > effective_max {
            return Err(CapacityError { requested: min_capacity, max: effective_max });
        }
        let grown = if expected > min_capacity {
            u64::from(expected)
                .next_multiple_of(elem_align::<T>())
                .min(u64::from(u32::MAX)) as u32
        } else {
            grown_capacity::<T>(self.capacity, min_capacity)
        };
        let new_capacity = grown.min(effective_max);

        let new_buf = Self::alloc(device, &self.label, new_capacity, self.usage);
        // Copy the live prefix (the old buffer's full capacity — every row
        // up to `self.capacity`, since this type has no notion of which
        // rows within that range are actually "in use"; that's the
        // caller's concern, this just preserves bytes faithfully).
        let copy_bytes = self.capacity as u64 * std::mem::size_of::<T>() as u64;
        if copy_bytes > 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dynamic-gpu-buffer-grow-copy"),
            });
            encoder.copy_buffer_to_buffer(&self.buf, 0, &new_buf, 0, copy_bytes);
            queue.submit([encoder.finish()]);
        }

        super::replaced_buffers::replaced(std::mem::replace(&mut self.buf, new_buf));
        self.capacity = new_capacity;
        self.epoch += 1;
        Ok(true)
    }

    /// Grows to at least `capacity` right now, if it doesn't already have
    /// that much — the exact same reallocation [`Self::ensure_capacity`]
    /// performs lazily on a crossing write, just performed on the caller's
    /// own schedule instead of whichever write happens to trigger it. Call
    /// ahead of a known-size batch operation (streaming in a sublevel with
    /// M known objects, spawning a wave of enemies from a design-time-known
    /// count) to move the reallocation cost off any per-frame critical
    /// path. A thin alias for `ensure_capacity` — kept as a separate,
    /// intention-revealing name because "ensure capacity because I'm about
    /// to need it right now, at this exact call site" and "reserve capacity
    /// ahead of a batch I haven't started yet" are different caller intents
    /// even though the mechanism is identical.
    pub fn reserve(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError> {
        self.ensure_capacity(device, queue, capacity)?;
        Ok(())
    }

    /// Shrinks to the smallest capacity that still covers
    /// `(highest_live_row + 1) * slack_factor`, rounded up — a no-op
    /// (returns `false`) if the current capacity is already at or below
    /// that target. `highest_live_row` must come from the caller (this
    /// type has no notion of which rows are "live" vs. stale-but-allocated
    /// — that's `World`'s/the caller's concern, via `entity_slots`/liveness
    /// tracking, not this buffer's). `slack_factor` should be `>= 1.0`
    /// (e.g. `1.5` leaves 50% headroom before the *next* growth is needed);
    /// passing exactly `1.0` shrinks as tight as possible, trading VRAM for
    /// a higher chance of needing to grow again soon.
    ///
    /// Reallocates as a real GPU-to-GPU copy of the surviving prefix, same
    /// cost profile as growth — call this at a natural boundary (a level
    /// unload, a large despawn batch settling), not every frame.
    pub fn shrink_to_fit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        highest_live_row: u32,
        slack_factor: f32,
    ) -> bool {
        debug_assert!(slack_factor >= 1.0, "slack_factor < 1.0 would shrink below the caller's own stated live-row watermark");
        let target = (((highest_live_row as u64 + 1) as f64 * slack_factor.max(1.0) as f64).ceil() as u64).min(u32::MAX as u64) as u32;
        if target >= self.capacity {
            return false;
        }
        let new_buf = Self::alloc(device, &self.label, target, self.usage);
        // Only the surviving prefix needs copying -- rows past `target`
        // are, by the caller's own claim (`highest_live_row`), not live,
        // so their bytes are not owed any preservation guarantee.
        let copy_bytes = target as u64 * std::mem::size_of::<T>() as u64;
        if copy_bytes > 0 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dynamic-gpu-buffer-shrink-copy"),
            });
            encoder.copy_buffer_to_buffer(&self.buf, 0, &new_buf, 0, copy_bytes);
            queue.submit([encoder.finish()]);
        }
        super::replaced_buffers::replaced(std::mem::replace(&mut self.buf, new_buf));
        self.capacity = target;
        self.epoch += 1;
        true
    }

    /// Writes `data` starting at row `offset`. Panics if `offset + data.len()`
    /// exceeds the current capacity — call [`Self::ensure_capacity`] first if
    /// the write might not fit; this type never grows implicitly on write
    /// (growth needs `&mut self`/a device, `write` deliberately doesn't, to
    /// stay usable from contexts that only have a shared reference).
    pub fn write(&self, queue: &wgpu::Queue, offset: u32, data: &[T]) {
        assert!(
            offset as u64 + data.len() as u64 <= self.capacity as u64,
            "write [{offset}, +{}) exceeds capacity {} — call ensure_capacity first",
            data.len(),
            self.capacity
        );
        if !data.is_empty() {
            queue.write_buffer(&self.buf, offset as u64 * std::mem::size_of::<T>() as u64, super::as_bytes(data));
        }
    }

    /// Same as [`Self::write`], but tolerates `data`'s byte length not being
    /// a multiple of `wgpu::COPY_BUFFER_ALIGNMENT` (4) — required once `T`
    /// is allowed to be ANY `Copy` type (`pulsar_world_registry::GpuRepr<T>`
    /// wraps it for exactly this reason), including ones smaller than 4
    /// bytes or whose size doesn't evenly divide 4 (a `GpuRepr<bool>` is 1
    /// byte). `wgpu::Queue::write_buffer` rejects a write whose byte length
    /// isn't 4-aligned outright — this pads the write with zero bytes up to
    /// the next 4-byte boundary before issuing it. The padding bytes' VALUE
    /// never matters (nothing reads past the caller's own logical element
    /// count — see [`super::var_len_pool::VarLenHandle::count`], which
    /// always holds the true count, never the padded one).
    ///
    /// This only fixes the SIZE half of `write_buffer`'s alignment
    /// requirement. Callers MUST separately ensure `offset`'s byte address
    /// (`offset * size_of::<T>()`) is itself a multiple of 4 — a 3-byte
    /// write at byte offset 5 is just as invalid as one at offset 4, for a
    /// different reason this method has no way to detect on its own. See
    /// [`elem_align`] — [`super::var_len_pool::VarLenGpuPool`] (the one
    /// caller that needs this) allocates every row on an `elem_align`-
    /// element boundary specifically so every offset it passes here is
    /// already byte-aligned.
    ///
    /// # Panics
    ///
    /// If the padded write would extend past this buffer's actual
    /// allocation (`capacity * size_of::<T>()` bytes) — i.e. the caller
    /// must reserve capacity for the PADDED element count, not just the
    /// logical one, or this has no safe room to round up into. Same
    /// "call `ensure_capacity` first" contract as [`Self::write`].
    pub fn write_padded(&self, queue: &wgpu::Queue, offset: u32, data: &[T]) {
        assert!(
            offset as u64 + data.len() as u64 <= self.capacity as u64,
            "write [{offset}, +{}) exceeds capacity {} — call ensure_capacity first",
            data.len(),
            self.capacity
        );
        if data.is_empty() {
            return;
        }
        let elem_size = std::mem::size_of::<T>() as u64;
        let byte_offset = offset as u64 * elem_size;
        let bytes = super::as_bytes(data);
        let align = wgpu::COPY_BUFFER_ALIGNMENT;
        let padded_len = (bytes.len() as u64).next_multiple_of(align);
        if padded_len == bytes.len() as u64 {
            // The overwhelmingly common case (any T whose size is already a
            // multiple of 4) — no padding needed, identical to `write`.
            queue.write_buffer(&self.buf, byte_offset, bytes);
            return;
        }
        debug_assert_eq!(
            byte_offset % align,
            0,
            "write_padded requires a 4-byte-aligned offset — see this method's own doc"
        );
        let buffer_end_bytes = self.capacity as u64 * elem_size;
        assert!(
            byte_offset + padded_len <= buffer_end_bytes,
            "write_padded [{byte_offset}, +{padded_len}) exceeds this buffer's real allocation \
             ({buffer_end_bytes} bytes) — the caller must reserve capacity padded to a 4-byte \
             multiple, not just the logical element count"
        );
        let mut padded = vec![0u8; padded_len as usize];
        padded[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(&self.buf, byte_offset, &padded);
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The label every (re)allocation of the buffer carries: the name the
    /// device's allocator report lists it under.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Bumped by exactly one on every reallocation caused by
    /// [`Self::ensure_capacity`]. Compare against a previously-cached value
    /// to know whether a bind group built against [`Self::buffer`] needs
    /// rebuilding.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuDynamicBufferFreeFns via (crate::boundary::api().gpu_dynamic_buffer_free);
    free {
        #[doc(hidden)]
        pub fn gcd(a: u64, b: u64) -> u64;
    }
}
