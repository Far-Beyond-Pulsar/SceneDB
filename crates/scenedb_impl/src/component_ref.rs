//! Typed and erased references to a component on an entity.
//!
//! These are the reference types scripts and other systems hold instead of
//! pointers: plain `Copy` values that name an entity and a component type,
//! and are checked against the live [`World`] on every access. A reference
//! to a despawned entity (or to a component the entity no longer has) simply
//! resolves to `None`; it can never reach another entity that later reuses
//! the slot, because [`Entity`] carries a generation.
//!
//! Both forms are runtime-only: [`ComponentId`] is assigned per process, so
//! anything persisted (level files, script sources) must store a stable
//! identity and resolve to these at load time.

#[allow(unused_imports)]
pub use pulsar_scenedb::component_ref::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use crate::component::{component_id, Component, ComponentId};
use crate::entity::Entity;
use crate::mut_guard::{Mut, MutDyn};
use crate::world::World;



pub(crate) trait ComponentRefComponentRefImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(entity: Entity, component: ComponentId) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_is_valid(&self, world: &World) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_get<'w>(&self, world: &'w World) -> Option<&'w dyn Any>;
    #[allow(dead_code, clippy::all)]
    fn imp_get_mut<'w>(&self, world: &'w mut World) -> Option<MutDyn<'w>>;
    #[cfg(feature = "reflection")]
    #[allow(dead_code, clippy::all)]
    fn imp_call(&self, world: &mut World, name: &str, args: &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, crate::ComponentCallError>;
}

impl ComponentRefComponentRefImpl for ComponentRef {
     fn imp_new(entity: Entity, component: ComponentId) -> Self {
        Self { entity, component }
    }

    /// Whether the entity is alive and still has the component.
     fn imp_is_valid(&self, world: &World) -> bool {
        world.imp_has_component(self.entity, self.component)
    }

    /// The component as `&dyn Any` of its own type.
     fn imp_get<'w>(&self, world: &'w World) -> Option<&'w dyn Any> {
        world.imp_get_dyn(self.entity, self.component)
    }

    /// Mutable access; the guard reports the write like `World::get_mut`.
     fn imp_get_mut<'w>(&self, world: &'w mut World) -> Option<MutDyn<'w>> {
        world.imp_get_dyn_mut(self.entity, self.component)
    }

     #[cfg(feature = "reflection")]
    /// Call the component method `name` (see [`crate::component_methods`]).
     fn imp_call(
        &self,
        world: &mut World,
        name: &str,
        args: &mut [Box<dyn Any>],
    ) -> Result<Option<Box<dyn Any>>, crate::ComponentCallError> {
        world.imp_call_component_method(self.entity, self.component, name, args)
    }

}

pub(crate) const API_COMPONENT_REF_COMPONENTREF: pulsar_scenedb::component_ref::ComponentRefComponentRefFns = pulsar_scenedb::component_ref::ComponentRefComponentRefFns {
    new: <ComponentRef as ComponentRefComponentRefImpl>::imp_new,
    is_valid: <ComponentRef as ComponentRefComponentRefImpl>::imp_is_valid,
    get: <ComponentRef as ComponentRefComponentRefImpl>::imp_get,
    get_mut: <ComponentRef as ComponentRefComponentRefImpl>::imp_get_mut,
    #[cfg(feature = "reflection")]
    call: <ComponentRef as ComponentRefComponentRefImpl>::imp_call,
};

















