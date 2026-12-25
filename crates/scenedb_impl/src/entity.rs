#[allow(unused_imports)]
pub use pulsar_scenedb::entity::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::fmt;



pub(crate) trait EntityEntityImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new(index: u32, generation: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_from_bits(bits: u64) -> Self;
}

impl EntityEntityImpl for Entity {
    #[inline]
     fn new(index: u32, generation: u32) -> Self {
        Self(((generation as u64) << 32) | (index as u64))
    }

    /// Construct an Entity from its raw packed u64 representation.
    #[inline]
     fn imp_from_bits(bits: u64) -> Self {
        Self(bits)
    }

}

pub(crate) const API_ENTITY_ENTITY: pulsar_scenedb::entity::EntityEntityFns = pulsar_scenedb::entity::EntityEntityFns {
    from_bits: <Entity as EntityEntityImpl>::imp_from_bits,
};


pub(crate) trait EntityDebugImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
}
impl EntityDebugImpl for Entity {
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Entity({}v{})", self.index(), self.generation())
    }
}

pub(crate) const API_ENTITY_ENTITY_DEBUG: pulsar_scenedb::entity::EntityDebugFns = pulsar_scenedb::entity::EntityDebugFns {
    fwd_debug_fmt: <Entity as EntityDebugImpl>::imp_fwd_debug_fmt,
};





/// [`EntitySlot::row`] of a slot no entity occupies.
pub(crate) const FREE_ROW: u32 = u32::MAX;

pub(crate) trait EntitySlotEntityImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn empty(generation: u32) -> Self;
}

impl EntitySlotEntityImpl for EntitySlot {
     fn empty(generation: u32) -> Self {
        Self {
            generation,
            archetype: crate::archetype::ArchetypeId::EMPTY,
            row: FREE_ROW,
        }
    }

}

