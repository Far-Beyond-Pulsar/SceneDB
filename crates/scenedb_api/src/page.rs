#![allow(unused_imports)]
use std::alloc::alloc_zeroed;
use std::alloc::dealloc;
use std::alloc::Layout;
use std::any::Any;
use std::mem::MaybeUninit;

/// Hard ceiling on per-page element capacity (spec §4.3).
pub const MAX_PAGE_CAPACITY: u32 = 1024;

/// Recommended default capacity (spec §4.3).
pub const DEFAULT_PAGE_CAPACITY: u32 = 256;

/// Combined per-element stride limit across all columns (spec §7.1, C2).
pub const MAX_STRIDE_BYTES: u32 = 128;

/// Every column starts on a cache-line boundary (spec §4.2).
pub const COLUMN_ALIGN: usize = 64;

/// Marker for types whose every byte pattern — in particular all-zero — is a
/// valid value, so a column of them may be handed out as `&[T]` over the
/// zero-initialised page allocation.
///
/// `unsafe` to implement: implementors guarantee zero-init validity and no
/// `Drop` glue. The M1b TypeToken layer builds the column-registration API on
/// top of this bound.
///
/// # Safety
/// All-zero bytes must be a valid value of `Self`, and `Self` must be `Copy`
/// with no `Drop`.
pub unsafe trait Pod: Copy {}

macro_rules! impl_pod {
    ($($t:ty),*) => { $(
        // SAFETY: zero is a value of every primitive integer and float.
        unsafe impl Pod for $t {}
    )* };
}

impl_pod!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);

/// Any fixed-size array of a `Pod` element is itself `Pod` -- purely
/// structural (an array has no padding between elements, and "all-zero
/// bytes valid" for each element trivially implies it for the whole array).
/// Generalizes what used to be a single one-off `unsafe impl Pod for
/// [f32; 16] {}` (C5's mat4 transform column) -- that flattening's own
/// column-major-layout contract (below) is unaffected, since `Pod` is a
/// marker trait with no methods: this blanket impl makes `[f32; 16]` `Pod`
/// through a more general rule, not a differently-behaved one. Also covers
/// every other fixed-size Pod array a `#[gpu]`-mirrored struct might want
/// (`[f32; 3]`/`[f32; 4]` colors and positions, `[u32; N]`, ...) that
/// previously had no coverage at all short of a one-off impl per size.
// SAFETY: an array of zero-valid, `Copy` elements is both.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Type-erased operations on a generic (non-Pod) column, so that `Page` and
/// `CellStorage` can swap / drop elements without knowing the concrete type.
#[expect(clippy::len_without_is_empty, reason = "no caller asks an erased column whether it is empty")]
#[doc(hidden)] pub trait GenericColumnAny: Send + Sync {
    fn push_row(&mut self);
    fn pop_row(&mut self);
    fn swap(&mut self, a: u32, b: u32);
    fn len(&self) -> usize;
    fn as_any_ref(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A column of non-Pod elements backed by `MaybeUninit<T>`.  Each slot is
/// either initialized (a valid `T`) or uninitialized; an initialization
/// bitmap tracks which is which.
pub struct GenericColumn<T: 'static> {
    #[doc(hidden)] pub data: Vec<MaybeUninit<T>>,
    #[doc(hidden)] pub init_bits: Vec<u64>,
}

#[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: holds for any `T`, so a column of `Rc` or `Cell` crosses threads")]
unsafe impl<T: 'static> Send for GenericColumn<T> {}

#[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: holds for any `T`, so a column of `Rc` or `Cell` is shared between threads")]
unsafe impl<T: 'static> Sync for GenericColumn<T> {}

impl<T: 'static> GenericColumn<T> {
    pub fn new(capacity: u32) -> Self {
        let cap = capacity as usize;
        Self {
            data: Vec::with_capacity(cap),
            init_bits: vec![0u64; cap.div_ceil(64)],
        }
    }

    #[expect(clippy::len_without_is_empty, reason = "no caller asks a column whether it is empty")]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx < self.data.len() && self.is_init(idx) {
            // SAFETY: the init bit of `idx` is set, so the slot holds a value.
            Some(unsafe { self.data[idx].assume_init_ref() })
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        if idx < self.data.len() && self.is_init(idx) {
            // SAFETY: the init bit of `idx` is set, so the slot holds a value.
            Some(unsafe { self.data[idx].assume_init_mut() })
        } else {
            None
        }
    }

    /// Write a value into slot `idx`.  Drops any previously-initialized value.
    pub fn set(&mut self, idx: usize, value: T) {
        if idx < self.data.len() && self.is_init(idx) {
            // SAFETY: the init bit is set, and the slot is overwritten below, so the value drops once.
            unsafe { self.data[idx].assume_init_drop(); }
            self.data[idx] = MaybeUninit::new(value);
        } else {
            // Extend vec if necessary (shouldn't happen in normal use — rows
            // are pushed before being written).
            while self.data.len() <= idx {
                self.data.push(MaybeUninit::uninit());
            }
            self.data[idx] = MaybeUninit::new(value);
        }
        self.set_init(idx);
    }

    /// Drop the value at `idx` and mark the slot uninitialized.
    pub fn free(&mut self, idx: usize) {
        if idx < self.data.len() && self.is_init(idx) {
            // SAFETY: the init bit is set, and the slot is overwritten below, so the value drops once.
            unsafe { self.data[idx].assume_init_drop(); }
            self.data[idx] = MaybeUninit::uninit();
            self.clear_init(idx);
        }
    }

    /// Swap elements and initialization bits at indices `a` and `b`.
    #[expect(
        clippy::undocumented_unsafe_blocks,
        reason = "unsound: writes through pointers made from shared borrows of the slots"
    )]
    pub fn swap(&mut self, a: u32, b: u32) {
        let (a, b) = (a as usize, b as usize);
        unsafe {
            std::ptr::swap(
                self.data[a].as_ptr() as *mut MaybeUninit<T>,
                self.data[b].as_ptr() as *mut MaybeUninit<T>,
            );
        }
        // Swap init bits to keep them in sync with data (§4.5: every swap
        // must preserve the init-bit→row invariant; the previous omission
        // was GAP-1 / the init-bit desync soundness hole).
        let init_a = self.is_init(a);
        let init_b = self.is_init(b);
        if init_a != init_b {
            self.init_bits[a / 64] ^= 1u64 << (a % 64);
            self.init_bits[b / 64] ^= 1u64 << (b % 64);
        }
    }

    #[doc(hidden)] pub fn is_init(&self, idx: usize) -> bool {
        self.init_bits[idx / 64] & (1u64 << (idx % 64)) != 0
    }

    #[doc(hidden)] pub fn set_init(&mut self, idx: usize) {
        self.init_bits[idx / 64] |= 1u64 << (idx % 64);
    }

    #[doc(hidden)] pub fn clear_init(&mut self, idx: usize) {
        self.init_bits[idx / 64] &= !(1u64 << (idx % 64));
    }
}

impl<T: 'static> Drop for GenericColumn<T> {
    fn drop(&mut self) {
        for idx in 0..self.data.len() {
            if self.is_init(idx) {
                // SAFETY: the init bit is set; the column is being dropped, so the value drops once.
                unsafe { self.data[idx].assume_init_drop(); }
            }
        }
    }
}

impl<T: 'static> GenericColumnAny for GenericColumn<T> {
    fn push_row(&mut self) {
        self.data.push(MaybeUninit::uninit());
    }

    fn pop_row(&mut self) {
        let idx = self.data.len().wrapping_sub(1);
        if self.is_init(idx) {
            // SAFETY: the init bit is set; it is cleared and the slot popped, so the value drops once.
            unsafe { self.data[idx].assume_init_drop(); }
            self.clear_init(idx);
        }
        self.data.pop();
    }

    fn swap(&mut self, a: u32, b: u32) {
        GenericColumn::swap(self, a, b);
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn as_any_ref(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A view over a Pod column's zero-initialized page memory.  Does not own
/// the data; the backing `Page` must outlive this view.
pub struct PodColumn<T: Pod> {
    #[doc(hidden)] pub data: *const T,
    #[doc(hidden)] pub len: usize,
    #[doc(hidden)] pub capacity: usize,
}

impl<T: Pod> PodColumn<T> {
    #[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: nothing ties the view to the page it points into, and its fields are public")]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

/// A typed column that is either backed by zero-initialized page memory
/// (Pod) or by `MaybeUninit<T>` heap storage (generic).
pub enum Column<T: Pod + 'static> {
    Pod(PodColumn<T>),
    Generic(GenericColumn<T>),
}

/// Size/alignment descriptor for one column's element type.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ColumnDesc {
    pub size: u32,
    pub align: u32,
}

impl ColumnDesc {
    pub const fn of<T>() -> Self {
        Self {
            size: std::mem::size_of::<T>() as u32,
            align: std::mem::align_of::<T>() as u32,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LayoutError {
    StrideExceeded { stride: u32 },
    BadCapacity { capacity: u32 },
    AlignmentExceeded { align: u32 },
}

/// Computed byte layout for a page: per-column offsets within one contiguous
/// allocation, every column 64-byte aligned (spec §4.2 page header contract).
#[derive(Clone, Debug)]
pub struct PageLayout {
    #[doc(hidden)] pub column_descs: Vec<ColumnDesc>,
    #[doc(hidden)] pub column_offsets: Vec<usize>,
    #[doc(hidden)] pub capacity: u32,
    #[doc(hidden)] pub total_bytes: usize,
}

impl PageLayout {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn column_count(&self) -> usize {
        self.column_descs.len()
    }

    pub fn column_descs(&self) -> &[ColumnDesc] {
        &self.column_descs
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct PageLayoutPageFns via (crate::boundary::api().page_pagelayout);
    impl PageLayout {
        pub fn new(columns: &[ColumnDesc], capacity: u32) -> Result<PageLayout, LayoutError>;
    }
}

/// One SoA page: a single 64-byte-aligned contiguous allocation holding all
/// Pod columns, plus a parallel `Vec` of type-erased [`GenericColumnAny`]
/// boxes for non-Pod columns.  `len` counts live+dead rows up to the
/// compaction frontier; the liveness bitmask (liveness.rs) tracks which
/// are alive.  Generic columns grow/shrink in lockstep with `push_row` /
/// `pop_row`.
pub struct Page {
    #[doc(hidden)] pub data: *mut u8,
    #[doc(hidden)] pub layout: PageLayout,
    #[doc(hidden)] pub alloc_layout: Layout,
    #[doc(hidden)] pub len: u32,
    #[doc(hidden)] pub generic_columns: Vec<Box<dyn GenericColumnAny>>,
}

// SAFETY: the page alone owns `data`, and the generic columns are `Send` by their trait.
unsafe impl Send for Page {}

// SAFETY: `data` is written only through `&mut self`, and the generic columns are `Sync` by their trait.
unsafe impl Sync for Page {}

impl Page {
    #[inline]
    pub fn len(&self) -> u32 {
        self.len
    }

    /// Returns `true` only if no rows have ever been pushed (`len == 0`).
    /// A page may have `len > 0` with every row dead — consult the liveness
    /// mask for true emptiness.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> u32 {
        self.layout.capacity
    }

    pub fn layout(&self) -> &PageLayout {
        &self.layout
    }

    /// Number of generic columns stored on this page.
    pub fn generic_column_count(&self) -> usize {
        self.generic_columns.len()
    }

    /// Access a generic column by index (type-safe via downcast).
    pub fn generic_column<T: 'static>(&self, idx: usize) -> Option<&GenericColumn<T>> {
        self.generic_columns
            .get(idx)?
            .as_any_ref()
            .downcast_ref::<GenericColumn<T>>()
    }

    /// Mutable access to a generic column by index.
    pub fn generic_column_mut<T: 'static>(&mut self, idx: usize) -> Option<&mut GenericColumn<T>> {
        self.generic_columns
            .get_mut(idx)?
            .as_any_mut()
            .downcast_mut::<GenericColumn<T>>()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct PagePageFns via (crate::boundary::api().page_page);
    impl Page {
        pub fn new(layout: &PageLayout) -> Page;
        /// Reserve the next row, returning its index. None when full.
        /// Also grows every generic column by one uninitialized slot.
        pub fn push_row(&mut self) -> Option<u32>;
        /// Drop the last row (used by swap-and-pop compaction).
        /// Also drops the trailing element of every generic column.
        pub fn pop_row(&mut self);
        /// Raw pointer to a column's first element (for tests / future SIMD).
        pub fn column_ptr(&self, col: usize) -> *const u8;
        /// Mutable raw pointer to a column's first element.
        #[doc(hidden)]
        pub fn column_ptr_mut(&mut self, col: usize) -> *mut u8;
    }
}

impl Page {
    pub fn column_slice<T: Pod>(&self, col: usize) -> &[T] {
        let len = self.assert_column::<T>(col);
        // SAFETY: column region holds `capacity` elements of size_of::<T>()
        // bytes, 64-byte aligned (≥ align_of::<T>(), enforced at layout
        // build), zero-initialised (valid for T: Pod), borrowed under &self.
        unsafe { std::slice::from_raw_parts(self.column_ptr(col) as *const T, len) }
    }

    pub fn column_slice_mut<T: Pod>(&mut self, col: usize) -> &mut [T] {
        let len = self.assert_column::<T>(col);
        let ptr = self.column_ptr_mut(col) as *mut T;
        // SAFETY: as column_slice, under &mut self with a *mut derived from &mut self.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Validates the column's element size matches `T` and returns the slice length.
    #[inline]
    #[doc(hidden)] pub fn assert_column<T>(&self, col: usize) -> usize {
        let desc = self.layout.column_descs[col];
        assert_eq!(
            desc.size as usize,
            std::mem::size_of::<T>(),
            "column type size mismatch"
        );
        self.layout.capacity as usize
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct PagePageFns2 via (crate::boundary::api().page_page2);
    impl Page {
        /// Raw bytes of a Pod column up to `rows` elements (for GPU sync).
        pub fn column_raw_bytes(&self, col: usize, rows: u32) -> &[u8];
    }
}

impl Drop for Page {
    fn drop(&mut self) { self.fwd_drop_drop() }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct PageDropFns via (crate::boundary::api().page_page_drop);
    impl Page {
        #[doc(hidden)]
        pub fn fwd_drop_drop(&mut self);
    }
}
