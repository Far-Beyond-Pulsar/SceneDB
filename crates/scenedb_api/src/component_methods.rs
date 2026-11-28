//! Methods callable on a component of an entity, keyed by [`ComponentId`].
//!
//! Two kinds of method make up a component's method set:
//!
//! - **Reflected methods** of the component type with a `&self` or
//!   `&mut self` receiver, registered with `#[reflect_method]` (see
//!   `pulsar_reflection::methods`). They see only the component value.
//! - **World methods**, registered with `#[world_method]` inside a
//!   [`component_methods`](crate::component_methods) block. They receive
//!   `(&mut World, Entity)` and can touch other components and entities
//!   (e.g. "look at another entity"). They can only be called while the
//!   entity has the component.
//!
//! Both present a [`MethodInfo`], so a scripting frontend lists "methods
//! callable on a reference to component X" without caring which kind a
//! method is. [`World::call_component_method`] calls either kind by name;
//! [`World::invoke_component_method`] calls a method resolved in advance
//! (what a script linker does once, instead of a name lookup per call).
//!
//! Writes go through the same change hooks as [`World::get_mut`]: a
//! `&mut self` reflected method borrows the component through a
//! [`crate::MutDyn`] guard, and a `&self` one through a shared borrow that
//! reports nothing.

#![allow(unused_imports)]
use std::any::Any;
use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use pulsar_reflection::methods::CallError;
use pulsar_reflection::methods::MethodInfo;
use pulsar_reflection::methods::Receiver;
use pulsar_reflection::methods::ReceiverKind;
use pulsar_reflection::methods::ReflectedMethod;
use pulsar_reflection::methods::TypeRef;
use pulsar_reflection::methods::METHOD_REGISTRY;
use crate::component::type_name;
use crate::component::type_of;
use crate::component::ComponentId;
use crate::entity::Entity;
use crate::world::World;

/// Shim for a world method: validates `args`, then calls the method with
/// the world and the entity. Same argument conventions as
/// `pulsar_reflection::methods::InvokeFn`.
pub type WorldInvokeFn =
    fn(&mut World, Entity, &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, CallError>;

/// A component method that receives `(&mut World, Entity)`.
pub struct WorldMethod {
    pub info: MethodInfo,
    pub invoke: WorldInvokeFn,
}

impl fmt::Debug for WorldMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_debug_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct WorldMethodDebugFns via (crate::boundary::api().component_methods_worldmethod_debug);
    impl WorldMethod {
        #[doc(hidden)]
        pub fn fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

/// One `#[component_methods]` block's world methods.
pub struct WorldMethodRegistration {
    pub component: TypeRef,
    pub methods: &'static [WorldMethod],
}

pulsar_reflection::inventory::collect!(WorldMethodRegistration);

/// A method callable on a component reference.
#[derive(Clone, Copy, Debug)]
pub enum ComponentMethod {
    Reflected(&'static ReflectedMethod),
    World(&'static WorldMethod),
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ComponentMethodComponentMethodsFns via (crate::boundary::api().component_methods_componentmethod);
    impl ComponentMethod {
        pub fn info(&self) -> &'static MethodInfo;
        pub fn name(&self) -> &'static str;
        /// Whether calling this can change the component (or, for a world
        /// method, anything in the world).
        pub fn mutates(&self) -> bool;
    }
}

/// Why [`World::call_component_method`] failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComponentCallError {
    /// The component type has no method with this name.
    NoSuchMethod {
        component: &'static str,
        method: String,
    },
    /// The entity is dead or does not have the component.
    MissingComponent {
        entity: Entity,
        component: &'static str,
    },
    /// The call was rejected (bad arguments) or the method returned `Err`.
    Call(CallError),
}

impl fmt::Display for ComponentCallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ComponentCallErrorDisplayFns via (crate::boundary::api().component_methods_componentcallerror_display);
    impl ComponentCallError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

impl std::error::Error for ComponentCallError {}

impl From<CallError> for ComponentCallError {
    fn from(err: CallError) -> Self {
        Self::Call(err)
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct WorldComponentMethodsFns via (crate::boundary::api().component_methods_world);
    impl World {
        /// Call method `name` on `entity`'s component `cid`.
        pub fn call_component_method(&mut self, entity: Entity, cid: ComponentId, name: &str, args: &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, ComponentCallError>;
        /// Call a method already resolved for component `cid` (by
        /// [`find_component_method`] or [`component_methods`]).
        pub fn invoke_component_method(&mut self, entity: Entity, cid: ComponentId, method: ComponentMethod, args: &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, ComponentCallError>;
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ComponentMethodsFreeFns via (crate::boundary::api().component_methods_free);
    free {
        /// Every method callable on a component with `TypeId` `ty`.
        pub fn component_methods_of_type(ty: TypeId) -> &'static [ComponentMethod];
        /// Every method callable on component `cid`.
        pub fn component_methods(cid: ComponentId) -> &'static [ComponentMethod];
        /// The method `name` on component `cid`.
        pub fn find_component_method(cid: ComponentId, name: &str) -> Option<ComponentMethod>;
    }
}
