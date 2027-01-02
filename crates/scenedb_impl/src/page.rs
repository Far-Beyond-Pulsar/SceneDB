#[allow(unused_imports)]
pub use pulsar_scenedb::page::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::any::Any;
use std::mem::MaybeUninit;













// C5 instance element: 64-byte mat4 transform. Kept in the graphics-free core
// so the transform column exists independent of the gpu feature.
//
// **Flattening convention (M3-β T5 review, empirically resolved on a real
// GPU — do not "fix" this to match the old wording):** the array is the
// COLUMN-MAJOR flattening, `array[4 * col + row] = M[row][col]`. That is
// exactly what a column-major math library's `to_cols_array()` produces, and
// what WGSL's `mat4x4<f32>` expects when the buffer is read as one — the
// shader then applies `m * vec4(local, 1.0)` directly, with no transpose.
//
// This comment previously read "row-major mat4", which is a landmine: its
// most natural literal reading (translation left at flat indices 12..14, the
// 3x3 rotation block written row-major) silently transposes the rotation, so
// the §11 |M_3x3| world-AABB extents come out as if built from R-transpose.
// Probed with Rz(30°)·Rx(40°) (a two-axis rotation — a single-axis one has
// |R| == |R^T| and cannot discriminate): correct flattening yields extent
// y = 1.9417 and the instance is visible; the naive row-major reading yields
// y = 1.7509 and the same instance is frustum-culled. Translation-only
// transforms are unaffected either way, which is why nothing caught this
// until a shader first consumed rotations. `[f32; 16]`'s `Pod`-ness now
// comes from the blanket impl above; this comment stays here, next to the
// type it's actually about.

// ── Non-Pod column support (pre-work item 1) ─────────────────────────────




















// ── End non-Pod column support ──────────────────────────────────────────









pub(crate) trait PageLayoutPageImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(columns: &[ColumnDesc], capacity: u32) -> Result<Self, LayoutError>;
}

impl PageLayoutPageImpl for PageLayout {
     fn imp_new(columns: &[ColumnDesc], capacity: u32) -> Result<Self, LayoutError> {
        if capacity == 0 || capacity > MAX_PAGE_CAPACITY {
            return Err(LayoutError::BadCapacity { capacity });
        }
        let stride: u32 = columns.iter().map(|c| c.size).sum();
        if stride > MAX_STRIDE_BYTES {
            return Err(LayoutError::StrideExceeded { stride });
        }
        let mut offsets = Vec::with_capacity(columns.len());
        let mut cursor = 0usize;
        for col in columns {
            if col.align as usize > COLUMN_ALIGN {
                return Err(LayoutError::AlignmentExceeded { align: col.align });
            }
            cursor = next_multiple(cursor, COLUMN_ALIGN);
            offsets.push(cursor);
            cursor += col.size as usize * capacity as usize;
        }
        Ok(Self {
            column_descs: columns.to_vec(),
            column_offsets: offsets,
            capacity,
            total_bytes: next_multiple(cursor, COLUMN_ALIGN),
        })
    }

}

pub(crate) const API_PAGE_PAGELAYOUT: pulsar_scenedb::page::PageLayoutPageFns = pulsar_scenedb::page::PageLayoutPageFns {
    new: <PageLayout as PageLayoutPageImpl>::imp_new,
};


#[inline]
fn next_multiple(n: usize, m: usize) -> usize {
    // m is always COLUMN_ALIGN (64); n is bounded by MAX_STRIDE_BYTES * MAX_PAGE_CAPACITY.
    n.div_ceil(m).checked_mul(m).expect("page layout size overflow")
}






pub(crate) trait PagePageImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(layout: &PageLayout) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_push_row(&mut self) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn imp_pop_row(&mut self);
    #[allow(dead_code, clippy::all)]
    fn push_generic_column(&mut self, col: Box<dyn GenericColumnAny>);
    #[allow(dead_code, clippy::all)]
    fn generic_columns(&self) -> &[Box<dyn GenericColumnAny>];
    #[allow(dead_code, clippy::all)]
    fn generic_columns_mut(&mut self) -> &mut [Box<dyn GenericColumnAny>];
    #[allow(dead_code, clippy::all)]
    fn imp_column_ptr(&self, col: usize) -> *const u8;
    #[allow(dead_code, clippy::all)]
    fn imp_column_ptr_mut(&mut self, col: usize) -> *mut u8;
}

impl PagePageImpl for Page {
     fn imp_new(layout: &PageLayout) -> Self {
        let alloc_layout =
            Layout::from_size_align(layout.total_bytes.max(COLUMN_ALIGN), COLUMN_ALIGN)
                .expect("page layout is valid");
        // SAFETY: size is non-zero (max'd with COLUMN_ALIGN), align is 64.
        let data = unsafe { alloc_zeroed(alloc_layout) };
        if data.is_null() {
            std::alloc::handle_alloc_error(alloc_layout);
        }
        Self {
            data,
            layout: layout.clone(),
            alloc_layout,
            len: 0,
            generic_columns: Vec::new(),
        }
    }

    /// Reserve the next row, returning its index. None when full.
    /// Also grows every generic column by one uninitialized slot.
     fn imp_push_row(&mut self) -> Option<u32> {
        if self.len >= self.layout.capacity {
            return None;
        }
        let row = self.len;
        self.len += 1;
        for gc in &mut self.generic_columns {
            gc.push_row();
        }
        Some(row)
    }

    /// Drop the last row (used by swap-and-pop compaction).
    /// Also drops the trailing element of every generic column.
     fn imp_pop_row(&mut self) {
        debug_assert!(self.len > 0);
        self.len -= 1;
        for gc in &mut self.generic_columns {
            gc.pop_row();
        }
    }

    /// Push a new generic column onto this page (used during cell construction).
     fn push_generic_column(&mut self, col: Box<dyn GenericColumnAny>) {
        self.generic_columns.push(col);
    }

    /// Iterate generic columns (for type-erased operations in CellStorage).
     fn generic_columns(&self) -> &[Box<dyn GenericColumnAny>] {
        &self.generic_columns
    }

    /// Mutable iteration over generic columns.
     fn generic_columns_mut(&mut self) -> &mut [Box<dyn GenericColumnAny>] {
        &mut self.generic_columns
    }

    /// Raw pointer to a column's first element (for tests / future SIMD).
     fn imp_column_ptr(&self, col: usize) -> *const u8 {
        // SAFETY: offset is within the allocation by PageLayout construction.
        unsafe { self.data.add(self.layout.column_offsets[col]) }
    }

    /// Mutable raw pointer to a column's first element.
     fn imp_column_ptr_mut(&mut self, col: usize) -> *mut u8 {
        // SAFETY: offset is within the allocation by PageLayout construction.
        unsafe { self.data.add(self.layout.column_offsets[col]) }
    }

}

pub(crate) const API_PAGE_PAGE: pulsar_scenedb::page::PagePageFns = pulsar_scenedb::page::PagePageFns {
    new: <Page as PagePageImpl>::imp_new,
    push_row: <Page as PagePageImpl>::imp_push_row,
    pop_row: <Page as PagePageImpl>::imp_pop_row,
    column_ptr: <Page as PagePageImpl>::imp_column_ptr,
    column_ptr_mut: <Page as PagePageImpl>::imp_column_ptr_mut,
};


pub(crate) trait PagePageImpl2: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_column_raw_bytes(&self, col: usize, rows: u32) -> &[u8];
    #[allow(dead_code, clippy::all)]
    fn column_raw_bytes_mut(&mut self, col: usize, rows: u32) -> &mut [u8];
}

impl PagePageImpl2 for Page {
    /// Raw bytes of a Pod column up to `rows` elements (for GPU sync).
     #[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: `rows` is a safe argument that is not checked against the capacity")]
     fn imp_column_raw_bytes(&self, col: usize, rows: u32) -> &[u8] {
        let desc = self.layout.column_descs[col];
        let byte_len = desc.size as usize * rows as usize;
        unsafe { std::slice::from_raw_parts(self.imp_column_ptr(col), byte_len) }
    }

    /// Mutable counterpart to [`Self::column_raw_bytes`] — for restoring a
    /// replicated snapshot's bytes directly into column memory
    /// (`crate::replication::Snapshot::restore_to_cells`).
     #[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: `rows` is a safe argument that is not checked against the capacity")]
     fn column_raw_bytes_mut(&mut self, col: usize, rows: u32) -> &mut [u8] {
        let desc = self.layout.column_descs[col];
        let byte_len = desc.size as usize * rows as usize;
        unsafe { std::slice::from_raw_parts_mut(self.imp_column_ptr_mut(col), byte_len) }
    }

}

pub(crate) const API_PAGE_PAGE2: pulsar_scenedb::page::PagePageFns2 = pulsar_scenedb::page::PagePageFns2 {
    column_raw_bytes: <Page as PagePageImpl2>::imp_column_raw_bytes,
};


pub(crate) trait PageDropImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_drop_drop(&mut self);
}
impl PageDropImpl for Page {
    fn imp_fwd_drop_drop(&mut self) {
        // SAFETY: data was allocated with alloc_layout in Page::new.
        unsafe { dealloc(self.data, self.alloc_layout) };
    }
}

pub(crate) const API_PAGE_PAGE_DROP: pulsar_scenedb::page::PageDropFns = pulsar_scenedb::page::PageDropFns {
    fwd_drop_drop: <Page as PageDropImpl>::imp_fwd_drop_drop,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn two_column_layout() -> PageLayout {
        // column 0: u64 entity ids; column 1: f32 bounds-min-x
        PageLayout::new(&[ColumnDesc::of::<u64>(), ColumnDesc::of::<f32>()], 256)
            .expect("layout fits stride budget")
    }

    #[test]
    fn columns_are_64_byte_aligned() {
        let page = Page::new(&two_column_layout());
        for col in 0..2 {
            let ptr = page.column_ptr(col) as usize;
            assert_eq!(ptr % 64, 0, "column {col} must start on a cache line");
        }
    }

    #[test]
    fn capacity_default_and_ceiling() {
        assert!(PageLayout::new(&[ColumnDesc::of::<u64>()], 1024).is_ok());
        assert!(PageLayout::new(&[ColumnDesc::of::<u64>()], 1025).is_err());
        assert!(PageLayout::new(&[ColumnDesc::of::<u64>()], 0).is_err());
    }

    #[test]
    fn stride_guardrail_128_bytes() {
        // 16 u64 columns = 128 bytes/element → ok; 17 → reject (C2).
        let cols: Vec<ColumnDesc> = (0..16).map(|_| ColumnDesc::of::<u64>()).collect();
        assert!(PageLayout::new(&cols, 256).is_ok());
        let cols: Vec<ColumnDesc> = (0..17).map(|_| ColumnDesc::of::<u64>()).collect();
        assert!(matches!(
            PageLayout::new(&cols, 256),
            Err(LayoutError::StrideExceeded { stride: 136 })
        ));
    }

    #[test]
    fn over_aligned_column_rejected() {
        #[repr(align(128))]
        #[derive(Copy, Clone)]
        struct Over(u8);
        // 128-byte alignment exceeds the 64-byte column boundary.
        assert!(matches!(
            PageLayout::new(&[ColumnDesc::of::<Over>()], 16),
            Err(LayoutError::AlignmentExceeded { align: 128 })
        ));
    }

    #[test]
    fn column_write_read_roundtrip() {
        let layout = two_column_layout();
        let mut page = Page::new(&layout);
        {
            let ids = page.column_slice_mut::<u64>(0);
            ids[0] = 0xDEAD_BEEF;
            ids[255] = 42;
        }
        {
            let xs = page.column_slice_mut::<f32>(1);
            xs[0] = -1.5;
        }
        let ids = page.column_slice::<u64>(0);
        assert_eq!(ids[0], 0xDEAD_BEEF);
        assert_eq!(ids[255], 42);
        let xs = page.column_slice::<f32>(1);
        assert_eq!(xs[0], -1.5);
    }

    #[test]
    fn len_starts_zero_capacity_from_layout() {
        let page = Page::new(&two_column_layout());
        assert_eq!(page.len(), 0);
        assert_eq!(page.capacity(), 256);
    }

    #[test]
    #[should_panic(expected = "column type size mismatch")]
    fn wrong_element_size_panics() {
        let page = Page::new(&two_column_layout());
        let _ = page.column_slice::<u32>(0); // column 0 is u64
    }

    #[test]
    fn mat4_array_is_a_column_type() {
        // [f32; 16] is a Pod column element (C5 instance mat4); size must be 64.
        let d = ColumnDesc::of::<[f32; 16]>();
        assert_eq!(d.size, 64);
    }
}
