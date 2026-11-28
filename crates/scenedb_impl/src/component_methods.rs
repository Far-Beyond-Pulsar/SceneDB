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

#[allow(unused_imports)]
pub use pulsar_scenedb::component_methods::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

use pulsar_reflection::methods::{
    CallError, MethodInfo, Receiver, ReceiverKind, ReflectedMethod, TypeRef, METHOD_REGISTRY,
};

use crate::component::{type_name, type_of, ComponentId};
use crate::entity::Entity;
use crate::world::World;





pub(crate) trait WorldMethodDebugImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
}
impl WorldMethodDebugImpl for WorldMethod {
    fn imp_fwd_debug_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorldMethod")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

pub(crate) const API_COMPONENT_METHODS_WORLDMETHOD_DEBUG: pulsar_scenedb::component_methods::WorldMethodDebugFns = pulsar_scenedb::component_methods::WorldMethodDebugFns {
    fwd_debug_fmt: <WorldMethod as WorldMethodDebugImpl>::imp_fwd_debug_fmt,
};







pub(crate) trait ComponentMethodComponentMethodsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_info(&self) -> &'static MethodInfo;
    #[allow(dead_code, clippy::all)]
    fn imp_name(&self) -> &'static str;
    #[allow(dead_code, clippy::all)]
    fn imp_mutates(&self) -> bool;
}

impl ComponentMethodComponentMethodsImpl for ComponentMethod {
     fn imp_info(&self) -> &'static MethodInfo {
        match self {
            Self::Reflected(method) => &method.info,
            Self::World(method) => &method.info,
        }
    }

     fn imp_name(&self) -> &'static str {
        self.imp_info().name
    }

    /// Whether calling this can change the component (or, for a world
    /// method, anything in the world).
     fn imp_mutates(&self) -> bool {
        match self {
            Self::Reflected(method) => method.receiver == ReceiverKind::Mut,
            Self::World(method) => !method.info.flags.side_effect_free,
        }
    }

}

pub(crate) const API_COMPONENT_METHODS_COMPONENTMETHOD: pulsar_scenedb::component_methods::ComponentMethodComponentMethodsFns = pulsar_scenedb::component_methods::ComponentMethodComponentMethodsFns {
    info: <ComponentMethod as ComponentMethodComponentMethodsImpl>::imp_info,
    name: <ComponentMethod as ComponentMethodComponentMethodsImpl>::imp_name,
    mutates: <ComponentMethod as ComponentMethodComponentMethodsImpl>::imp_mutates,
};




pub(crate) trait ComponentCallErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
}
impl ComponentCallErrorDisplayImpl for ComponentCallError {
    fn imp_fwd_display_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchMethod { component, method } => {
                write!(f, "{component} has no method `{method}`")
            }
            Self::MissingComponent { entity, component } => {
                write!(f, "{entity:?} has no {component}")
            }
            Self::Call(err) => std::fmt::Display::fmt(err, f),
        }
    }
}

pub(crate) const API_COMPONENT_METHODS_COMPONENTCALLERROR_DISPLAY: pulsar_scenedb::component_methods::ComponentCallErrorDisplayFns = pulsar_scenedb::component_methods::ComponentCallErrorDisplayFns {
    fwd_display_fmt: <ComponentCallError as ComponentCallErrorDisplayImpl>::imp_fwd_display_fmt,
};





/// Every `#[component_methods]` block's world methods: this copy's, and
/// every attached copy's (see `crate::runtime`).
static WORLD_METHODS: crate::runtime::AppendList<WorldMethodRegistration> =
    crate::runtime::AppendList::new(|| {
        pulsar_reflection::inventory::iter::<WorldMethodRegistration>
            .into_iter()
            .collect()
    });

/// Component methods by component `TypeId`, built from [`METHOD_REGISTRY`]
/// and [`WORLD_METHODS`], and built again when an attached copy adds to
/// either (the old table is leaked).
static BY_TYPE: AtomicPtr<HashMap<TypeId, Vec<ComponentMethod>>> =
    AtomicPtr::new(std::ptr::null_mut());
static BY_TYPE_WRITE: Mutex<()> = Mutex::new(());

/// Every type's reflected methods with a receiver, then its world methods. A
/// world method that shares a reflected method's name is dropped (names are
/// how scripts bind).
fn build_by_type() -> HashMap<TypeId, Vec<ComponentMethod>> {
    let mut by_type: HashMap<TypeId, Vec<ComponentMethod>> = HashMap::new();
    for ty in METHOD_REGISTRY.types() {
        let methods: Vec<_> = ty
            .methods
            .iter()
            .filter(|m| m.receiver != ReceiverKind::None)
            .map(|m| ComponentMethod::Reflected(m))
            .collect();
        if !methods.is_empty() {
            by_type.insert(ty.ty.type_id(), methods);
        }
    }
    for registration in WORLD_METHODS.get() {
        let methods = by_type.entry(registration.component.type_id()).or_default();
        for method in registration.methods {
            if methods.iter().any(|m| m.imp_name() == method.info.name) {
                tracing::error!(
                    "duplicate component method {}::{}; keeping the first",
                    registration.component.type_name(),
                    method.info.name
                );
                continue;
            }
            methods.push(ComponentMethod::World(method));
        }
    }
    by_type
}

fn by_type_locked() -> &'static HashMap<TypeId, Vec<ComponentMethod>> {
    let table = BY_TYPE.load(Ordering::Acquire);
    if !table.is_null() {
        // SAFETY: tables are leaked, never freed.
        return unsafe { &*table };
    }
    let built = Box::leak(Box::new(build_by_type()));
    BY_TYPE.store(built, Ordering::Release);
    built
}

/// This copy's table (the runtime's function, for the copy that owns it).
pub(crate) fn own_methods_of_type(ty: TypeId) -> &'static [ComponentMethod] {
    let table = BY_TYPE.load(Ordering::Acquire);
    let table = if table.is_null() {
        let _write = BY_TYPE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        by_type_locked()
    } else {
        // SAFETY: tables are leaked, never freed.
        unsafe { &*table }
    };
    table.get(&ty).map_or(&[], Vec::as_slice)
}

/// Add an attached copy's world methods, and pick up the reflected methods
/// its reflection registrations added.
pub(crate) fn extend(registrations: &[&'static WorldMethodRegistration]) {
    let _write = BY_TYPE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    WORLD_METHODS.extend(registrations);
    BY_TYPE.store(Box::leak(Box::new(build_by_type())), Ordering::Release);
}

/// Take the world methods that libraries loaded since then added to this copy's
/// `inventory` list (see `crate::runtime::refresh`), and rebuild the table if
/// it gained any or `reflected` says the reflected methods did. A library's
/// copy of a block the host has (same component, same method names) is not a
/// second one.
pub(crate) fn refresh(reflected: bool) {
    let _write = BY_TYPE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let gained = WORLD_METHODS.gained(
        pulsar_reflection::inventory::iter::<WorldMethodRegistration>.into_iter(),
        |r| {
            let names: Vec<_> = r.methods.iter().map(|m| m.info.name).collect();
            (r.component.type_id(), names)
        },
    );
    if gained.is_empty() && !reflected {
        return;
    }
    if !gained.is_empty() {
        WORLD_METHODS.extend(&gained);
    }
    // A table not built yet reads everything when it is.
    if !BY_TYPE.load(Ordering::Acquire).is_null() {
        BY_TYPE.store(Box::leak(Box::new(build_by_type())), Ordering::Release);
    }
}

/// Every method callable on a component with `TypeId` `ty`.
pub fn component_methods_of_type(ty: TypeId) -> &'static [ComponentMethod] {
    (crate::runtime::runtime().component_methods)(ty)
}

/// Every method callable on component `cid`.
pub fn component_methods(cid: ComponentId) -> &'static [ComponentMethod] {
    component_methods_of_type(type_of(cid))
}

/// The method `name` on component `cid`.
pub fn find_component_method(cid: ComponentId, name: &str) -> Option<ComponentMethod> {
    component_methods(cid)
        .iter()
        .copied()
        .find(|m| m.imp_name() == name)
}

pub(crate) trait WorldComponentMethodsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_call_component_method(&mut self, entity: Entity, cid: ComponentId, name: &str, args: &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, ComponentCallError>;
    #[allow(dead_code, clippy::all)]
    fn imp_invoke_component_method(&mut self, entity: Entity, cid: ComponentId, method: ComponentMethod, args: &mut [Box<dyn Any>]) -> Result<Option<Box<dyn Any>>, ComponentCallError>;
}

impl WorldComponentMethodsImpl for World {
    /// Call method `name` on `entity`'s component `cid`.
     fn imp_call_component_method(
        &mut self,
        entity: Entity,
        cid: ComponentId,
        name: &str,
        args: &mut [Box<dyn Any>],
    ) -> Result<Option<Box<dyn Any>>, ComponentCallError> {
        let method =
            find_component_method(cid, name).ok_or_else(|| ComponentCallError::NoSuchMethod {
                component: type_name(cid),
                method: name.to_owned(),
            })?;
        self.imp_invoke_component_method(entity, cid, method, args)
    }

    /// Call a method already resolved for component `cid` (by
    /// [`find_component_method`] or [`component_methods`]).
     fn imp_invoke_component_method(
        &mut self,
        entity: Entity,
        cid: ComponentId,
        method: ComponentMethod,
        args: &mut [Box<dyn Any>],
    ) -> Result<Option<Box<dyn Any>>, ComponentCallError> {
        let missing = || ComponentCallError::MissingComponent {
            entity,
            component: type_name(cid),
        };
        let result = match method {
            ComponentMethod::Reflected(method) if method.receiver == ReceiverKind::Mut => {
                if !self.imp_has_component(entity, cid) {
                    return Err(missing());
                }
                validate_reflected_args(method, args).map_err(ComponentCallError::Call)?;
                let mut guard = self.imp_get_dyn_mut(entity, cid).ok_or_else(missing)?;
                method.call(Receiver::Mut(&mut *guard), args)
            }
            ComponentMethod::Reflected(method) => {
                let value = self.imp_get_dyn(entity, cid).ok_or_else(missing)?;
                method.call(Receiver::Ref(value), args)
            }
            ComponentMethod::World(method) => {
                if !self.imp_has_component(entity, cid) {
                    return Err(missing());
                }
                (method.invoke)(self, entity, args)
            }
        };
        result.map_err(ComponentCallError::Call)
    }

}

pub(crate) const API_COMPONENT_METHODS_WORLD: pulsar_scenedb::component_methods::WorldComponentMethodsFns = pulsar_scenedb::component_methods::WorldComponentMethodsFns {
    call_component_method: <World as WorldComponentMethodsImpl>::imp_call_component_method,
    invoke_component_method: <World as WorldComponentMethodsImpl>::imp_invoke_component_method,
};


/// Validate the script-facing arguments before `invoke_component_method`
/// obtains a `MutDyn` guard. The reflected shim validates these again when
/// it invokes the method; doing the metadata check here keeps rejected calls
/// from firing mutable-borrow hooks (journals or GPU uploads).
fn validate_reflected_args(
    method: &ReflectedMethod,
    args: &[Box<dyn Any>],
) -> Result<(), CallError> {
    if args.len() != method.info.params.len() {
        return Err(CallError::ArgCount {
            expected: method.info.params.len(),
            found: args.len(),
        });
    }

    for (index, (arg, param)) in args.iter().zip(method.info.params).enumerate() {
        if arg.as_ref().type_id() != param.ty.type_id() {
            return Err(CallError::ArgType {
                index,
                expected: param.ty.type_name(),
            });
        }
    }
    Ok(())
}

pub(crate) const API_COMPONENT_METHODS_FREE: pulsar_scenedb::component_methods::ComponentMethodsFreeFns = pulsar_scenedb::component_methods::ComponentMethodsFreeFns {
    component_methods_of_type,
    component_methods,
    find_component_method,
};
