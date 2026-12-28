#![allow(unused_imports)]
use std::fmt;

/// A lightweight handle to an entity in the ECS [`World`](crate::World).
///
/// Internally a packed `u64`: the lower 32 bits are the entity index (slot in
/// [`World::entity_slots`]) and the upper 32 bits are the generation counter.
/// The generation is incremented each time the slot is recycled, which lets
/// [`World::is_alive`] reject stale handles.
///
/// `Entity` is `Copy`, cheap to pass around, and `DANGLING` can be used as
/// a sentinel value.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Entity(#[doc(hidden)] pub u64);

impl Entity {
    /// The slot index within [`World::entity_slots`](crate::World).
    #[inline]
    pub fn index(self) -> u32 {
        self.0 as u32
    }

    /// The generation counter for stale-handle detection.
    ///
    /// Each time a slot is recycled the generation is incremented.  An entity
    /// handle is alive iff its generation matches its slot's and the slot is occupied.
    #[inline]
    pub fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Sentinel value for a dead or null entity.
    ///
    /// `u64::MAX` â€” guaranteed not to collide with any valid entity because
    /// entity indices are bounded by the slot-vec length.  Useful as an
    /// initialiser for option-like patterns without heap allocation.
    pub const DANGLING: Entity = Entity(u64::MAX);

    /// Raw packed u64 representation (for serialization).
    #[inline]
    pub fn bits(self) -> u64 {
        self.0
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct EntityEntityFns via (crate::boundary::api().entity_entity);
    impl Entity {
        /// Construct an Entity from its raw packed u64 representation.
        pub fn from_bits(bits: u64) -> Entity;
    }
}

impl fmt::Debug for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_debug_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct EntityDebugFns via (crate::boundary::api().entity_entity_debug);
    impl Entity {
        #[doc(hidden)]
        pub fn fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

impl fmt::Display for Entity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[derive(Clone, Debug)]
#[doc(hidden)] pub struct EntitySlot {
    pub generation: u32,
    pub archetype: crate::archetype::ArchetypeId,
    /// [`EntitySlot::FREE_ROW`] while no entity occupies the slot.
    pub row: u32,
}

impl EntitySlot {
    /// [`EntitySlot::row`] of a slot no entity occupies.
    pub const FREE_ROW: u32 = u32::MAX;
}
