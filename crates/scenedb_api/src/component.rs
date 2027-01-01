#![allow(unused_imports)]
use std::any::Any;
use std::any::TypeId;
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;
use crate::runtime::runtime;

/// A dense `u32` identifier assigned to each component type.
///
/// IDs are allocated sequentially from 1 on first access via
/// [`component_id::<T>()`].  ID 0 is reserved and never assigned â€” it
/// corresponds to `None` in the column Vec.
///
/// Columns in [`Archetype`](crate::Archetype) are indexed directly by
/// `ComponentId.0 as usize`, so lookups are a single Vec index rather
/// than a hash-map probe.
///
/// # Note
///
/// A previous implementation used a per-monomorphisation `OnceLock`, but
/// this triggered linker ICF (identical-code folding) on macOS, which
/// merged the statics across different `T` and caused CID collisions.
/// The current approach is one table ([`KnownIds`]) over the process's
/// [`runtime`](crate::runtime), which every linked copy of this crate shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ComponentId(pub u32);

/// Returns the canonical [`ComponentId`] for `T`, registering it on first call.
///
/// # Performance
///
/// - **Hot path** (known): a look into [`KnownIds`], which the implementation
///   holds and every thread reads.
/// - **Cold path** (first call per type): asks the process's runtime, which
///   makes it known.
#[inline]
pub fn component_id<T: 'static>() -> ComponentId {
    let type_id = TypeId::of::<T>();
    let known = crate::boundary::api().component_ids.get(type_id);
    known.unwrap_or_else(|| {
        component_id_of(
            type_id,
            std::any::type_name::<T>(),
            std::mem::size_of::<T>(),
            std::mem::align_of::<T>(),
        )
    })
}

/// The ids of the types asked for so far. Every typed read and write of a
/// component asks for one, so asking is a look at one place of a table that is
/// only ever added to: no call, no lock and nothing of the thread's own.
#[doc(hidden)]
pub struct KnownIds([OnceLock<(TypeId, ComponentId)>; KnownIds::PLACES]);

impl KnownIds {
    /// A process has hundreds of component types.
    const PLACES: usize = 2048;
    /// How many places a type may be in, one after the other. One that finds
    /// them all taken is never known, only slower to ask for.
    const TRIES: usize = 16;

    #[doc(hidden)]
    pub const fn new() -> Self {
        Self([const { OnceLock::new() }; Self::PLACES])
    }

    #[inline]
    fn places(&self, type_id: TypeId) -> impl Iterator<Item = &OnceLock<(TypeId, ComponentId)>> {
        // A `TypeId` is a hash already: its own bits say where it is.
        struct Bits(u64);
        impl Hasher for Bits {
            fn finish(&self) -> u64 {
                self.0
            }
            fn write(&mut self, bytes: &[u8]) {
                for &byte in bytes {
                    self.0 = self.0.rotate_left(8) ^ u64::from(byte);
                }
            }
            fn write_u64(&mut self, bits: u64) {
                self.0 = bits;
            }
        }
        let mut bits = Bits(0);
        type_id.hash(&mut bits);
        let first = bits.0 as usize;
        (first..first.wrapping_add(Self::TRIES)).map(|at| &self.0[at % Self::PLACES])
    }

    /// The id of a type that is known.
    #[doc(hidden)]
    #[inline]
    pub fn get(&self, type_id: TypeId) -> Option<ComponentId> {
        for place in self.places(type_id) {
            let (known, id) = place.get()?;
            if *known == type_id {
                return Some(*id);
            }
        }
        None
    }

    /// From now on `type_id` is known to be `id`.
    #[doc(hidden)]
    pub fn learn(&self, type_id: TypeId, id: ComponentId) {
        for place in self.places(type_id) {
            if place.get_or_init(|| (type_id, id)).0 == type_id {
                return;
            }
        }
    }
}

/// What `World` needs to store a component whose concrete type it only sees
/// at run time: a constructor for an empty column of that type. Captured
/// once, by [`register_component`], where `T` is still concrete.
#[derive(Clone, Copy)]
#[doc(hidden)] pub struct ErasedComponentInfo {
    #[doc(hidden)] pub id: ComponentId,
    #[doc(hidden)] pub new_column: fn() -> Box<dyn ErasedColumn>,
}

#[doc(hidden)] pub fn new_column_of<T: Component>() -> Box<dyn ErasedColumn> {
    Box::new(Column::<T>::new())
}

/// Register `T` for type-erased insertion through
/// [`crate::World::insert_dyn`], returning its [`ComponentId`].
///
/// Erased insertion receives only a `Box<dyn Any>`, which cannot build the
/// typed column a first value of `T` needs; this captures that constructor
/// while `T` is concrete. Idempotent. Registration is explicit and never a
/// side effect of a typed insert, so whether `insert_dyn` accepts a type does
/// not depend on what else happened to run first.
pub fn register_component<T: Component>() -> ComponentId {
    let id = component_id::<T>();
    (runtime().register_erased)(
        TypeId::of::<T>(),
        ErasedComponentInfo {
            id,
            new_column: new_column_of::<T>,
        },
    );
    id
}

/// Marker trait for types that can be stored as ECS components.
///
/// Automatically implemented for any `T: Any + Send + Sync + 'static`.
/// Components are stored in contiguous `Vec<T>` columns within their
/// archetype â€” not in sparse maps or hash tables.
pub trait Component: Any + Send + Sync + 'static {}

impl<T: Any + Send + Sync + 'static> Component for T {}

#[doc(hidden)] pub trait ErasedColumn: Any + Send + Sync {
    fn type_id(&self) -> TypeId;
    fn len(&self) -> usize;
    /// The values the column has memory for.
    fn capacity(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove the value at `row` (swap-remove semantics, returns a
    /// heap-allocated pointer to the moved-out value).  The caller is
    /// responsible for dropping the returned pointer.
    ///
    /// # Safety
    /// - `row` must be < `self.len()`.
    unsafe fn swap_remove_erased(&mut self, row: usize) -> *mut ();
    /// Push a value previously obtained from `swap_remove_erased` into this
    /// column.  Takes ownership of the pointer.
    ///
    /// # Safety
    /// - `ptr` must be a valid, properly-aligned, heap-allocated value of the
    ///   concrete type stored in this column.
    unsafe fn push_erased(&mut self, ptr: *mut ());
    /// Drop the value at `ptr` (a raw pointer returned by
    /// `swap_remove_erased`).  Only the value is dropped â€” the allocation
    /// itself is freed.
    ///
    /// # Safety
    /// - `ptr` must be a valid, properly-aligned, heap-allocated value of the
    ///   concrete type stored in this column.
    unsafe fn drop_erased(&self, ptr: *mut ());

    /// Push an owned boxed value. Returns it unchanged if it is not this
    /// column's type.
    fn push_boxed(
        &mut self,
        value: Box<dyn Any + Send + Sync>,
    ) -> Result<(), Box<dyn Any + Send + Sync>>;
    /// Replace the value at `row` with an owned boxed value, returning the
    /// old one. Returns the new value unchanged (and leaves the row as it
    /// was) if it is not this column's type.
    fn replace_boxed(
        &mut self,
        row: usize,
        value: Box<dyn Any + Send + Sync>,
    ) -> Result<Box<dyn Any + Send + Sync>, Box<dyn Any + Send + Sync>>;
    /// Swap-remove the value at `row` and return it boxed.
    fn swap_remove_boxed(&mut self, row: usize) -> Box<dyn Any + Send + Sync>;

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Return a raw pointer to the element at `row`.
    ///
    /// # Safety
    /// - `row` must be < `self.len()`.
    unsafe fn get_raw(&self, row: usize) -> *const ();

    /// Return a properly-typed `&dyn Any` for the element at `row` -- unlike
    /// [`as_any`](Self::as_any) (which erases to the *column*, `Column<T>`,
    /// whose `TypeId` is useless for element-level lookups), this erases to
    /// `T` itself, so `value.type_id() == TypeId::of::<T>()` and callers can
    /// hand it to anything keyed by a component's own `TypeId` -- in
    /// particular `pulsar_reflection::RUNTIME_TYPE_REGISTRY`, for
    /// structured (nested-struct/enum/wrapper-aware) inspection of a live
    /// row without the caller knowing `T` at compile time. Safe: unlike
    /// `get_raw`, no pointer arithmetic or unsafe deref is exposed to the
    /// caller, `row` is bounds-checked here.
    ///
    /// # Panics
    /// Panics if `row >= self.len()` (same bound `get_raw`'s safety
    /// contract requires the caller to already uphold; enforced here
    /// instead of left unchecked, since this method is otherwise safe).
    fn get_any(&self, row: usize) -> &dyn Any;
    /// Mutable counterpart to [`get_any`](Self::get_any), erased to the
    /// element type `T`. Bounds-checked; panics if `row >= self.len()`.
    fn get_any_mut(&mut self, row: usize) -> &mut dyn Any;
    /// Return a mutable raw pointer to the element at `row`.
    ///
    /// # Safety
    /// - `row` must be < `self.len()`.
    unsafe fn get_raw_mut(&mut self, row: usize) -> *mut ();

    fn new_empty(&self) -> Box<dyn ErasedColumn>;

    /// Size in bytes of a single element in this column.
    fn element_size(&self) -> usize;

    /// Alignment (bytes) of a single element in this column. Used by the
    /// archetype-migration fast path ([`swap_remove_into`](Self::swap_remove_into)/
    /// [`push_from`](Self::push_from)) to decide whether an element fits a
    /// fixed-capacity inline scratch buffer without a heap allocation.
    fn element_align(&self) -> usize;

    /// Zero-allocation counterpart to [`swap_remove_erased`](Self::swap_remove_erased):
    /// removes the element at `row` (swap-remove semantics) and moves its
    /// bytes directly into `dst` via `ptr::write` — no `Box`, no heap
    /// allocation. `dst` takes logical ownership of the moved value (its
    /// destructor does NOT run as part of this call); the caller must
    /// eventually move it out via [`push_from`](Self::push_from) (or
    /// otherwise drop it in place), exactly once.
    ///
    /// # Safety
    /// - `row` must be `< self.len()`.
    /// - `dst` must be valid for writes of `self.element_size()` bytes and
    ///   aligned to at least `self.element_align()`.
    unsafe fn swap_remove_into(&mut self, row: usize, dst: *mut u8);

    /// Zero-allocation counterpart to [`push_erased`](Self::push_erased):
    /// reads `self.element_size()` bytes from `src` via `ptr::read` (taking
    /// logical ownership — `src`'s bytes must not be read, written, or
    /// dropped again after this call) and pushes the resulting value onto
    /// this column.
    ///
    /// # Safety
    /// - `src` must point at a valid, initialized, properly-aligned
    ///   instance of this column's element type, readable for
    ///   `self.element_size()` bytes.
    unsafe fn push_from(&mut self, src: *const u8);
}

#[doc(hidden)] pub struct Column<T: Component> {
    pub data: Vec<T>,
}

impl<T: Component> Column<T> {
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
}

impl<T: Component> Default for Column<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Component> ErasedColumn for Column<T> {
    fn type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn capacity(&self) -> usize {
        self.data.capacity()
    }

    // SAFETY: row < self.data.len() (caller guarantees)
    unsafe fn swap_remove_erased(&mut self, row: usize) -> *mut () {
        // SAFETY: caller guarantees row is in bounds
        let val = self.data.swap_remove(row);
        // Box + leak to get a stable *mut () that the caller can push or drop.
        Box::into_raw(Box::new(val)) as *mut ()
    }

    // SAFETY: ptr is a valid Box<T> for this column's T (caller guarantees)
    unsafe fn push_erased(&mut self, ptr: *mut ()) {
        // SAFETY: recreate the Box from the raw pointer so Drop runs
        // after the value is moved into the Vec.
        let val = *Box::from_raw(ptr as *mut T);
        self.data.push(val);
    }

    // SAFETY: ptr is a valid Box<T> for this column's T (caller guarantees)
    unsafe fn drop_erased(&self, ptr: *mut ()) {
        // SAFETY: reconstruct Box to run Drop, then it falls out of scope.
        drop(Box::from_raw(ptr as *mut T));
    }

    fn push_boxed(
        &mut self,
        value: Box<dyn Any + Send + Sync>,
    ) -> Result<(), Box<dyn Any + Send + Sync>> {
        let value = value.downcast::<T>()?;
        self.data.push(*value);
        Ok(())
    }

    fn replace_boxed(
        &mut self,
        row: usize,
        value: Box<dyn Any + Send + Sync>,
    ) -> Result<Box<dyn Any + Send + Sync>, Box<dyn Any + Send + Sync>> {
        let value = value.downcast::<T>()?;
        Ok(Box::new(std::mem::replace(&mut self.data[row], *value)))
    }

    fn swap_remove_boxed(&mut self, row: usize) -> Box<dyn Any + Send + Sync> {
        Box::new(self.data.swap_remove(row))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    unsafe fn get_raw(&self, row: usize) -> *const () {
        self.data.as_ptr().add(row) as *const ()
    }

    fn get_any(&self, row: usize) -> &dyn Any {
        &self.data[row]
    }

    fn get_any_mut(&mut self, row: usize) -> &mut dyn Any {
        &mut self.data[row]
    }

    unsafe fn get_raw_mut(&mut self, row: usize) -> *mut () {
        self.data.as_mut_ptr().add(row) as *mut ()
    }

    fn new_empty(&self) -> Box<dyn ErasedColumn> {
        Box::new(Column::<T>::new())
    }

    fn element_size(&self) -> usize {
        std::mem::size_of::<T>()
    }

    fn element_align(&self) -> usize {
        std::mem::align_of::<T>()
    }

    // SAFETY: row < self.data.len() (caller guarantees); dst is valid for
    // size_of::<T>() writes, aligned to align_of::<T>() (caller guarantees).
    unsafe fn swap_remove_into(&mut self, row: usize, dst: *mut u8) {
        // SAFETY: caller guarantees row is in bounds. This is an ordinary
        // safe Vec::swap_remove -- `val` is a fully-owned, on-the-stack `T`.
        let val = self.data.swap_remove(row);
        // SAFETY: caller guarantees `dst` is valid + aligned for a `T`.
        // `ptr::write` moves `val`'s bytes into `dst` and does NOT run
        // `val`'s destructor -- exactly the "dst now owns this value"
        // handoff the trait method's contract documents.
        unsafe { std::ptr::write(dst as *mut T, val) };
    }

    // SAFETY: src points at a valid, initialized, properly-aligned T
    // (caller guarantees).
    unsafe fn push_from(&mut self, src: *const u8) {
        // SAFETY: caller guarantees `src` is a valid, readable, aligned
        // `T`. `ptr::read` copies it out by value (bitwise move semantics
        // -- `src`'s bytes must never be read/dropped again, which is
        // exactly the trait method's documented caller obligation).
        let val = unsafe { std::ptr::read(src as *const T) };
        self.data.push(val);
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ComponentFreeFns via (crate::boundary::api().component_free);
    free {
        #[doc(hidden)]
        pub fn component_id_of(tid: TypeId, name: &'static str, size: usize, align: usize) -> ComponentId;
        /// Resolve a [`TypeId`] to its [`ComponentId`].
        ///
        /// # Panics
        ///
        /// Panics if `type_id` has not been registered via [`component_id::<T>()`].
        pub fn resolve_id(type_id: TypeId) -> ComponentId;
        /// Resolve a [`TypeId`] to its [`ComponentId`], or `None` if no
        /// `component_id::<T>()` call has registered it yet. The non-panicking
        /// counterpart of [`resolve_id`].
        pub fn try_resolve_id(type_id: TypeId) -> Option<ComponentId>;
        /// Whether `type_id` has been registered with [`register_component`].
        pub fn is_registered_for_erased_insert(type_id: TypeId) -> bool;
        /// Returns the total number of component types registered so far.
        ///
        /// This is the number of distinct `T` for which `component_id::<T>()` has
        /// been called across all threads.
        pub fn component_count() -> u32;
        /// Returns the [`TypeId`] corresponding to a [`ComponentId`].
        ///
        /// Used internally for downcast validation in column access.
        ///
        /// # Panics
        ///
        /// Panics if `id` has not been registered.
        pub fn type_of(id: ComponentId) -> TypeId;
        /// Returns the `std::any::type_name::<T>()` recorded for `id` when its type
        /// was first registered via [`component_id::<T>()`]. Display only -- not
        /// guaranteed stable across Rust versions or crate rebuilds; used by
        /// telemetry/tooling to label a `ComponentId` without compile-time knowledge
        /// of the concrete component type.
        ///
        /// # Panics
        ///
        /// Panics if `id` has not been registered.
        pub fn type_name(id: ComponentId) -> &'static str;
    }
}
