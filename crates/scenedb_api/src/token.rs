#![allow(unused_imports)]
use crate::component::component_id;
use crate::component::ComponentId;
use crate::page::ColumnDesc;
use crate::page::Pod;
#[cfg(feature = "reflection")]
use pulsar_reflection::RuntimeTypeInfo;
#[cfg(feature = "reflection")]
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;
use std::any::TypeId;
use std::hash::Hash;
use std::hash::Hasher;

/// Trait for types that carry a [`TypeToken`].  Automatically implemented
/// for every `T: Pod + 'static` via the blanket impl.  Derive macros for
/// SceneComponent types will generate manual impls.
pub trait HasTypeToken {
    fn type_token() -> TypeToken;
}

impl<T: Pod + 'static> HasTypeToken for T {
    fn type_token() -> TypeToken {
        TypeToken::of::<T>()
    }
}

/// A dense, typed handle to a registered SceneDB column type (spec §7,
/// CONTRACTS.md C7).
///
/// Binds three things for a column element type `T: Pod`:
/// - a **dense `ComponentId`** (the crate's existing sequential u32 id-space,
///   reused so SceneDB columns and ECS components share one id allocator);
/// - the **`ColumnDesc`** (size/align) used to lay the column out in a page;
/// - the **`TypeId`**, used to look up the optional `pulsar_reflection`
///   `RuntimeTypeInfo` for serialization / editor metadata.
///
/// A `TypeToken` is `Copy` and cheap; construct it with [`TypeToken::of`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TypeToken {
    #[doc(hidden)] pub id: ComponentId,
    #[doc(hidden)] pub type_id: TypeId,
    #[doc(hidden)] pub desc: ColumnDesc,
}

impl Hash for TypeToken {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // `id` is the dense canonical key (an injective function of the type);
        // hashing it alone is sufficient and consistent with the derived `Eq`.
        self.id.hash(state);
    }
}

impl TypeToken {
    /// Token for column element type `T`. Allocates `T`'s dense id on first
    /// use (per-process), then returns the same id forever.  Requires `Pod`
    /// because the token carries a [`ColumnDesc`] for SoA layout.
    #[must_use]
    pub fn of<T: Pod + 'static>() -> Self {
        Self {
            id: component_id::<T>(),
            type_id: TypeId::of::<T>(),
            desc: ColumnDesc::of::<T>(),
        }
    }

    /// The dense column-type id (== `component_id::<T>()`).
    #[inline]
    #[must_use]
    pub fn id(self) -> ComponentId {
        self.id
    }

    /// The column layout descriptor for one element.
    #[inline]
    #[must_use]
    pub fn desc(self) -> ColumnDesc {
        self.desc
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TypeTokenTokenFns via (crate::boundary::api().token_typetoken);
    impl TypeToken {
        #[cfg(feature = "reflection")]
        /// The `pulsar_reflection` metadata for this type, if it was registered
        /// (via `#[derive(Reflectable)]` / `#[pulsar_type]`). `None` for bare Pod
        /// types with no reflection registration — those still work as columns;
        /// they just carry no serialization/editor metadata.
        #[must_use]
        pub fn type_info(self) -> Option<&'static RuntimeTypeInfo>;
    }
}
