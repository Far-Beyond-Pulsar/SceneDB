#![allow(unused_imports)]
use std::fmt;

/// A packed 64-bit handle per SceneDB 2.0 spec §3 / CONTRACTS.md C1.
///
/// Bits 0–31: stable slot index. Bits 32–63: generation.
/// Generation 0 is permanently reserved as invalid; live generations start at 1.
/// Unlike row positions, the slot index is stable for the allocation lifetime —
/// the registry's slot→row table absorbs compaction movement.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Handle(#[doc(hidden)] pub u64);

#[cfg(feature = "reflection")]
impl pulsar_reflection::Reflectable for Handle {
    fn type_info() -> &'static pulsar_reflection::RuntimeTypeInfo { <Handle>::fwd_reflectable_type_info() }

    fn serialize(&self, serializer: &mut dyn pulsar_reflection::TypeSerializer) -> pulsar_reflection::ReflectResult<()> { self.fwd_reflectable_serialize(serializer) }

    fn deserialize(deserializer: &mut dyn pulsar_reflection::TypeDeserializer) -> pulsar_reflection::ReflectResult<Self> { <Handle>::fwd_reflectable_deserialize(deserializer) }

    fn clone_any(&self) -> Box<dyn std::any::Any> { self.fwd_reflectable_clone_any() }
}

#[cfg(feature = "reflection")]
pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct HandleReflectableFns via (crate::boundary::api().handle_handle_reflectable);
    impl Handle {
        #[doc(hidden)]
        pub fn fwd_reflectable_type_info() -> &'static pulsar_reflection::RuntimeTypeInfo;
        #[doc(hidden)]
        pub fn fwd_reflectable_serialize(&self, serializer: &mut dyn pulsar_reflection::TypeSerializer) -> pulsar_reflection::ReflectResult<()>;
        #[doc(hidden)]
        pub fn fwd_reflectable_deserialize(deserializer: &mut dyn pulsar_reflection::TypeDeserializer) -> pulsar_reflection::ReflectResult<Handle>;
        #[doc(hidden)]
        pub fn fwd_reflectable_clone_any(&self) -> Box<dyn std::any::Any>;
    }
}

impl Handle {
    /// The canonical invalid handle (all zero — generation 0).
    pub const INVALID: Handle = Handle(0);

    /// Constructs a handle from a raw slot index and generation.
    ///
    /// Passing `generation = 0` produces an invalid handle. The registry always
    /// starts allocations at generation 1.
    #[inline]
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (index as u64))
    }

    /// Stable slot index (bits 0–31). NOT a row offset — resolve through the
    /// registry's slot→row table.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0 as u32
    }

    /// Generation (bits 32–63). 0 = invalid.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Returns `true` if this handle has a non-zero generation.
    ///
    /// A zero generation is permanently reserved as invalid (spec §3, C1).
    /// Note: slot index 0 is valid; only generation 0 is not.
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation() != 0
    }

    /// The raw packed value (e.g. for GPU upload).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }
}

impl fmt::Debug for Handle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_debug_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct HandleDebugFns via (crate::boundary::api().handle_handle_debug);
    impl Handle {
        #[doc(hidden)]
        pub fn fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

#[cfg(feature = "reflection")]
pulsar_reflection::inventory::submit! {
    pulsar_reflection::RuntimeTypeRegistration {
        type_info: <Handle as pulsar_reflection::Reflectable>::type_info,
        serialize_json: |value: &dyn std::any::Any| {
            let typed = value.downcast_ref::<Handle>().ok_or_else(|| pulsar_reflection::ReflectError::TypeMismatch {
                expected: "Handle",
                found: format!("{:?}", value.type_id()),
            })?;
            let mut serializer = pulsar_reflection::JsonSerializer::new();
            <Handle as pulsar_reflection::Reflectable>::serialize(typed, &mut serializer)?;
            Ok(serializer.into_json())
        },
        deserialize_json: |value: pulsar_reflection::serde_json::Value| {
            let mut deserializer = pulsar_reflection::JsonDeserializer::new(value);
            let typed = <Handle as pulsar_reflection::Reflectable>::deserialize(&mut deserializer)?;
            Ok(Box::new(typed) as Box<dyn std::any::Any>)
        },
    }
}
