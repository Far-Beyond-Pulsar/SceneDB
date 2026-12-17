#[allow(unused_imports)]
pub use pulsar_scenedb::token::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::component::{component_id, ComponentId};
use crate::page::{ColumnDesc, Pod};
#[cfg(feature = "reflection")]
use pulsar_reflection::{RuntimeTypeInfo, RUNTIME_TYPE_REGISTRY};
use std::any::TypeId;
use std::hash::{Hash, Hasher};









pub(crate) trait TypeTokenTokenImpl: Sized {
    #[cfg(feature = "reflection")]
    #[allow(dead_code, clippy::all)]
    fn imp_type_info(self) -> Option<&'static RuntimeTypeInfo>;
}

impl TypeTokenTokenImpl for TypeToken {
     #[cfg(feature = "reflection")]
    /// The `pulsar_reflection` metadata for this type, if it was registered
    /// (via `#[derive(Reflectable)]` / `#[pulsar_type]`). `None` for bare Pod
    /// types with no reflection registration — those still work as columns;
    /// they just carry no serialization/editor metadata.
    #[inline]
    #[must_use]
     fn imp_type_info(self) -> Option<&'static RuntimeTypeInfo> {
        RUNTIME_TYPE_REGISTRY.get_by_id(self.type_id)
    }

}

pub(crate) const API_TOKEN_TYPETOKEN: pulsar_scenedb::token::TypeTokenTokenFns = pulsar_scenedb::token::TypeTokenTokenFns {
    #[cfg(feature = "reflection")]
    type_info: <TypeToken as TypeTokenTokenImpl>::imp_type_info,
};


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_carries_dense_id_and_layout() {
        let t = TypeToken::of::<f32>();
        assert_eq!(t.desc(), crate::page::ColumnDesc::of::<f32>());
        // Same type → same dense id (stable across calls).
        assert_eq!(TypeToken::of::<f32>().id(), t.id());
        // Different types → different ids.
        assert_ne!(TypeToken::of::<u32>().id(), t.id());
    }

    #[test]
    fn token_id_matches_component_id() {
        // The token id-space IS the crate's ComponentId allocator (C7).
        assert_eq!(TypeToken::of::<u64>().id(), crate::component::component_id::<u64>());
    }

    #[cfg(feature = "reflection")]
    #[test]
    fn unregistered_type_has_no_reflection_info() {
        // A bare Pod type not registered with pulsar_reflection resolves to None.
        struct LocalUnregistered(#[allow(dead_code)] u32);
        // SAFETY: trivially Pod for the test (Copy + zero-valid). Not exported.
        unsafe impl crate::page::Pod for LocalUnregistered {}
        impl Clone for LocalUnregistered { fn clone(&self) -> Self { Self(self.0) } }
        impl Copy for LocalUnregistered {}
        assert!(TypeToken::of::<LocalUnregistered>().type_info().is_none());
    }
}
