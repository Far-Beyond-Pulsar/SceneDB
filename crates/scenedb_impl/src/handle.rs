#[allow(unused_imports)]
pub use pulsar_scenedb::handle::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::fmt;



#[cfg(feature = "reflection")]
pub(crate) trait HandleReflectableImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_reflectable_type_info() -> &'static pulsar_reflection::RuntimeTypeInfo;
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_reflectable_serialize(&self, serializer: &mut dyn pulsar_reflection::TypeSerializer) -> pulsar_reflection::ReflectResult<()>;
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_reflectable_deserialize(deserializer: &mut dyn pulsar_reflection::TypeDeserializer) -> pulsar_reflection::ReflectResult<Self>;
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_reflectable_clone_any(&self) -> Box<dyn std::any::Any>;
}
#[cfg(feature = "reflection")]
impl HandleReflectableImpl for Handle {
    fn imp_fwd_reflectable_type_info() -> &'static pulsar_reflection::RuntimeTypeInfo {
        static CELL: std::sync::OnceLock<pulsar_reflection::RuntimeTypeInfo> = std::sync::OnceLock::new();
        CELL.get_or_init(|| {
            let fields: &'static [pulsar_reflection::FieldInfo] = Box::leak(Box::new([
                pulsar_reflection::FieldInfo::new("bits", <u64 as pulsar_reflection::Reflectable>::type_info(), 0),
            ]));
            pulsar_reflection::RuntimeTypeInfo {
                type_id: std::any::TypeId::of::<Handle>(),
                type_name: "Handle",
                size: std::mem::size_of::<Handle>(),
                align: std::mem::align_of::<Handle>(),
                structure: pulsar_reflection::TypeStructure::Struct { fields },
                color: None,
            }
        })
    }
    fn imp_fwd_reflectable_serialize(&self, serializer: &mut dyn pulsar_reflection::TypeSerializer) -> pulsar_reflection::ReflectResult<()> {
        let bits = self.bits();
        serializer.serialize_struct(&[("bits", &bits as &dyn std::any::Any)])
    }
    fn imp_fwd_reflectable_deserialize(deserializer: &mut dyn pulsar_reflection::TypeDeserializer) -> pulsar_reflection::ReflectResult<Self> {
        let fields = deserializer.deserialize_struct(Self::imp_fwd_reflectable_type_info().fields().unwrap())?;
        let bits = fields.get("bits")
            .and_then(|value| value.downcast_ref::<u64>())
            .copied()
            .ok_or_else(|| pulsar_reflection::ReflectError::MissingField { struct_name: "Handle", field_name: "bits" })?;
        Ok(Self(bits))
    }
    fn imp_fwd_reflectable_clone_any(&self) -> Box<dyn std::any::Any> { Box::new(*self) }
}

#[cfg(feature = "reflection")]
pub(crate) const API_HANDLE_HANDLE_REFLECTABLE: pulsar_scenedb::handle::HandleReflectableFns = pulsar_scenedb::handle::HandleReflectableFns {
    fwd_reflectable_type_info: <Handle as HandleReflectableImpl>::imp_fwd_reflectable_type_info,
    fwd_reflectable_serialize: <Handle as HandleReflectableImpl>::imp_fwd_reflectable_serialize,
    fwd_reflectable_deserialize: <Handle as HandleReflectableImpl>::imp_fwd_reflectable_deserialize,
    fwd_reflectable_clone_any: <Handle as HandleReflectableImpl>::imp_fwd_reflectable_clone_any,
};



pub(crate) trait HandleDebugImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
}
impl HandleDebugImpl for Handle {
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}v{})", self.index(), self.generation())
    }
}

pub(crate) const API_HANDLE_HANDLE_DEBUG: pulsar_scenedb::handle::HandleDebugFns = pulsar_scenedb::handle::HandleDebugFns {
    fwd_debug_fmt: <Handle as HandleDebugImpl>::imp_fwd_debug_fmt,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_and_unpacks() {
        let h = Handle::new(14, 2);
        assert_eq!(h.index(), 14);
        assert_eq!(h.generation(), 2);
    }

    #[test]
    fn generation_zero_is_invalid() {
        assert!(!Handle::new(14, 0).is_valid());
        assert!(Handle::new(14, 1).is_valid());
        assert!(!Handle::INVALID.is_valid());
        assert_eq!(Handle::INVALID.index(), 0);
        assert_eq!(Handle::INVALID.generation(), 0);
    }

    #[test]
    fn max_index_and_generation_roundtrip() {
        let h = Handle::new(u32::MAX, u32::MAX);
        assert_eq!(h.index(), u32::MAX);
        assert_eq!(h.generation(), u32::MAX);
    }

    #[test]
    fn bits_round_trip() {
        let h = Handle::new(14, 2);
        assert_eq!(h.bits(), (2u64 << 32) | 14u64);
        assert_eq!(Handle::INVALID.bits(), 0);
    }

    #[test]
    fn debug_format() {
        assert_eq!(format!("{:?}", Handle::new(14, 2)), "Handle(14v2)");
        assert_eq!(format!("{:?}", Handle::INVALID), "Handle(0v0)");
    }
}
