#[allow(unused_imports)]
pub use pulsar_scenedb::cell_type::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::component::ComponentId;
use crate::page::{ColumnDesc, GenericColumnAny, LayoutError, MAX_STRIDE_BYTES};
use crate::token::TypeToken;
use std::any::TypeId;







pub(crate) trait CellTypeDebugImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_debug_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl CellTypeDebugImpl for CellType {
    fn imp_fwd_debug_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CellType")
            .field("name", &self.name)
            .field("tokens", &self.tokens)
            .field("generic_entries", &self.generic_entries.len())
            .finish()
    }
}

pub(crate) const API_CELL_TYPE_CELLTYPE_DEBUG: pulsar_scenedb::cell_type::CellTypeDebugFns = pulsar_scenedb::cell_type::CellTypeDebugFns {
    fwd_debug_fmt: <CellType as CellTypeDebugImpl>::imp_fwd_debug_fmt,
};

pub(crate) trait CellTypeCellTypeImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(name: &'static str) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_with(self, token: TypeToken) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_build(self) -> Result<RegisteredCellType, CellTypeError>;
}

impl CellTypeCellTypeImpl for CellType {
    #[must_use]
     fn imp_new(name: &'static str) -> Self {
        Self { name, tokens: Vec::new(), generic_entries: Vec::new() }
    }

    /// Declare the next user Pod column. Order is significant: it becomes the
    /// user-column index.
    #[must_use]
     fn imp_with(mut self, token: TypeToken) -> Self {
        self.tokens.push(token);
        self
    }

    /// Validate and freeze the layout. Performs the **holistic** stride check
    /// across the implicit u32 slot-ID column plus every declared Pod user
    /// column (§7.1): splitting a layout into many small columns cannot bypass
    /// the 128-byte budget. Generic columns are not subject to the stride
    /// budget (they are stored outside the SoA allocation).
     fn imp_build(self) -> Result<RegisteredCellType, CellTypeError> {
        if self.tokens.is_empty() && self.generic_entries.is_empty() {
            return Err(CellTypeError::Empty);
        }
        // Reject duplicate Pod column types (same dense id declared twice).
        let mut seen = std::collections::HashSet::with_capacity(self.tokens.len());
        for token in &self.tokens {
            if !seen.insert(token.id()) {
                return Err(CellTypeError::DuplicateColumn { id: token.id() });
            }
        }
        // Also check generic entries don't clash with Pod entries.
        for gen in &self.generic_entries {
            if !seen.insert(gen.component_id) {
                return Err(CellTypeError::DuplicateColumn { id: gen.component_id });
            }
        }
        // Holistic stride: slot-ID column (u32 = 4 bytes) + all Pod user columns.
        let user_stride: u32 = self.tokens.iter().map(|t| t.desc().size).sum();
        let stride = user_stride + ColumnDesc::of::<u32>().size;
        if stride > MAX_STRIDE_BYTES {
            return Err(CellTypeError::StrideExceeded { stride });
        }
        Ok(RegisteredCellType {
            name: self.name,
            tokens: self.tokens,
            generic_entries: self.generic_entries,
        })
    }

}

pub(crate) const API_CELL_TYPE_CELLTYPE: pulsar_scenedb::cell_type::CellTypeCellTypeFns = pulsar_scenedb::cell_type::CellTypeCellTypeFns {
    new: <CellType as CellTypeCellTypeImpl>::imp_new,
    with: <CellType as CellTypeCellTypeImpl>::imp_with,
    build: <CellType as CellTypeCellTypeImpl>::imp_build,
};




pub(crate) trait RegisteredCellTypeDebugImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_debug_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl RegisteredCellTypeDebugImpl for RegisteredCellType {
    fn imp_fwd_debug_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredCellType")
            .field("name", &self.name)
            .field("tokens", &self.tokens)
            .field("generic_entries", &self.generic_entries.len())
            .finish()
    }
}

pub(crate) const API_CELL_TYPE_REGISTEREDCELLTYPE_DEBUG: pulsar_scenedb::cell_type::RegisteredCellTypeDebugFns = pulsar_scenedb::cell_type::RegisteredCellTypeDebugFns {
    fwd_debug_fmt: <RegisteredCellType as RegisteredCellTypeDebugImpl>::imp_fwd_debug_fmt,
};



pub(crate) trait RegisteredCellTypeCellTypeImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_column_index(&self, token: TypeToken) -> Option<usize>;
    #[allow(dead_code, clippy::all)]
    fn imp_user_descs(&self) -> Vec<ColumnDesc>;
    #[allow(dead_code, clippy::all)]
    fn imp_token_ids(&self) -> Vec<ComponentId>;
    #[allow(dead_code, clippy::all)]
    fn generic_descs(&self) -> Vec<(ComponentId, TypeId)>;
}

impl RegisteredCellTypeCellTypeImpl for RegisteredCellType {
    /// User-column index for a token, or None if the token isn't part of this
    /// cell type.
    #[must_use]
     fn imp_column_index(&self, token: TypeToken) -> Option<usize> {
        self.tokens.iter().position(|t| t.id() == token.id())
    }

    /// The Pod user-column `ColumnDesc` list (in declaration order) for building
    /// the page layout.
    #[must_use]
     fn imp_user_descs(&self) -> Vec<ColumnDesc> {
        self.tokens.iter().map(|t| t.desc()).collect()
    }

    /// Token dense ids in declaration order (for building token→index maps).
    #[must_use]
     fn imp_token_ids(&self) -> Vec<ComponentId> {
        self.tokens.iter().map(|t| t.id()).collect()
    }

    /// Generic entry descriptor data (component id + type id) in declaration
    /// order.
     fn generic_descs(&self) -> Vec<(ComponentId, TypeId)> {
        self.generic_entries
            .iter()
            .map(|e| (e.component_id, e.type_id))
            .collect()
    }

}

pub(crate) const API_CELL_TYPE_REGISTEREDCELLTYPE: pulsar_scenedb::cell_type::RegisteredCellTypeCellTypeFns = pulsar_scenedb::cell_type::RegisteredCellTypeCellTypeFns {
    column_index: <RegisteredCellType as RegisteredCellTypeCellTypeImpl>::imp_column_index,
    user_descs: <RegisteredCellType as RegisteredCellTypeCellTypeImpl>::imp_user_descs,
    token_ids: <RegisteredCellType as RegisteredCellTypeCellTypeImpl>::imp_token_ids,
};


#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::TypeToken;

    #[test]
    fn builds_layout_from_tokens() {
        let ct = CellType::new("test")
            .with(TypeToken::of::<f32>())
            .with(TypeToken::of::<u32>())
            .build()
            .unwrap();
        assert_eq!(ct.user_column_count(), 2);
        // Token resolves to its user-column index in declaration order.
        assert_eq!(ct.column_index(TypeToken::of::<f32>()), Some(0));
        assert_eq!(ct.column_index(TypeToken::of::<u32>()), Some(1));
        assert_eq!(ct.column_index(TypeToken::of::<u64>()), None);
    }

    // Four DISTINCT 32-byte Pod column types for the stride test (using the
    // same token twice would trip the duplicate check before the stride check).
    // These exist only as distinct column types for the stride fixture; their
    // field is never read (TypeToken::of keys on the type, not the value).
    #[allow(dead_code)] #[derive(Copy, Clone)] struct B32([u8; 32]);
    #[allow(dead_code)] #[derive(Copy, Clone)] struct C32([u8; 32]);
    #[allow(dead_code)] #[derive(Copy, Clone)] struct D32([u8; 32]);
    #[allow(dead_code)] #[derive(Copy, Clone)] struct E32([u8; 32]);
    // SAFETY: all-zero is valid for a byte array; Copy, no Drop.
    unsafe impl crate::page::Pod for B32 {}
    // SAFETY: as above.
    unsafe impl crate::page::Pod for C32 {}
    // SAFETY: as above.
    unsafe impl crate::page::Pod for D32 {}
    // SAFETY: as above.
    unsafe impl crate::page::Pod for E32 {}

    #[test]
    fn holistic_stride_check_rejects_over_budget() {
        // 4 distinct × 32 bytes = 128 user bytes + the 4-byte slot column → 132.
        let r = CellType::new("fat")
            .with(TypeToken::of::<B32>())
            .with(TypeToken::of::<C32>())
            .with(TypeToken::of::<D32>())
            .with(TypeToken::of::<E32>())
            .build();
        // Holistic budget counts the slot-ID column too: 128 + 4 = 132 > 128.
        assert!(matches!(r, Err(CellTypeError::StrideExceeded { stride: 132 })));
    }

    #[test]
    fn duplicate_token_rejected() {
        let r = CellType::new("dup")
            .with(TypeToken::of::<f32>())
            .with(TypeToken::of::<f32>())
            .build();
        assert!(matches!(r, Err(CellTypeError::DuplicateColumn { .. })));
    }
}
