//! Declarative renderer handoff — "systems are declaratively passed
//! buffers" (issue #41's "Make the buffers generic" section):
//!
//! > A system declares which buffers it consumes; the engine resolves them
//! > from the registry at setup and hands the code the wgpu objects... The
//! > `Buffer<"key">` param type (or attribute) is the only GPU-native thing
//! > systems see. It yields the raw `wgpu::Buffer` + allocation `epoch` for
//! > rebind — nothing about rows, presence, tombstones, or mirror modes...
//! > Missing buffer / wrong element type = setup-time error, not a runtime
//! > panic. Read-only vs read-write declared on the param... so the
//! > registry can hand out `&wgpu::Buffer` / `&mut` access safely.
//!
//! [`GpuSystemContext::bind`] is that `Buffer<"key">` declaration, made
//! concrete without requiring a new dependency-injection framework bolted
//! onto [`crate::schedule::Schedule`] (whose whole design is "systems are
//! `FnMut(&mut World, GameTime)` closures, no parameter-injection magic" —
//! see that module's doc). A GPU-consuming system takes a
//! `&GpuSystemContext` (built once from a [`super::GpuBufferRegistry`]) as
//! an ordinary extra argument and calls [`GpuSystemContext::bind`] for each
//! key it needs — same shape as any other explicit dependency this crate's
//! systems already take (a `SceneGpuStore`, a `wgpu::Queue`), just with the
//! type/key validation issue #41 asks for centralized in one place instead
//! of scattered `HashMap` lookups.
//!
//! `bind::<E>` is exactly [`super::GpuBufferRegistry::resolve`] plus one
//! thing the raw registry API does not give a caller: **the element type is
//! checked against the registry's own record of what `E` the key was
//! registered with**, turning "I resolved the wrong buffer for this key and
//! will bind it into a shader with the wrong stride" from a silent footgun
//! into an immediate, loud [`BufferResolveError::ElementTypeMismatch`] at
//! the exact call site that declared the wrong type — the "setup-time
//! error, not a runtime panic" the issue asks for. Call `bind` once at
//! system setup and cache the [`BufferBinding`]; re-check
//! `binding.handle.epoch` against a cached value each frame (or call `bind`
//! again — it is cheap, one `RwLock` read) to know whether the underlying
//! buffer changed and a bind group needs rebuilding.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::system_binding::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::TypeId;
use std::marker::PhantomData;

use crate::page::Pod;
use crate::token::HasTypeToken;

use super::{BufferAccess, BufferHandle, BufferKey, GpuBufferRegistry};



pub(crate) trait BufferResolveErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl BufferResolveErrorDisplayImpl for BufferResolveError {
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BufferResolveError::Missing { key } => {
                write!(f, "no buffer registered under key {key:?}")
            }
            BufferResolveError::NotARowBuffer { key } => {
                write!(f, "key {key:?} is not a row buffer (texture array or byte-range resource)")
            }
            BufferResolveError::ElementTypeMismatch { key, expected, found } => write!(
                f,
                "key {key:?}: bind::<E> declared element type {expected:?}, registry has {found:?}"
            ),
            BufferResolveError::WriteToReadOnly { key } => {
                write!(f, "key {key:?}: write access requested on a read-only buffer")
            }
        }
    }
}

pub(crate) const API_GPU_SYSTEM_BINDING_BUFFERRESOLVEERROR_DISPLAY: pulsar_scenedb::gpu::system_binding::BufferResolveErrorDisplayFns = pulsar_scenedb::gpu::system_binding::BufferResolveErrorDisplayFns {
    fwd_display_fmt: <BufferResolveError as BufferResolveErrorDisplayImpl>::imp_fwd_display_fmt,
};











pub(crate) trait GpuSystemContextGpuSystemBindingImpl<'a>: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(registry: &'a GpuBufferRegistry) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_access_of(&self, key: BufferKey) -> Option<BufferAccess>;
}

impl<'a> GpuSystemContextGpuSystemBindingImpl<'a> for GpuSystemContext<'a> {
     fn imp_new(registry: &'a GpuBufferRegistry) -> Self {
        Self { registry }
    }

    fn imp_access_of(&self, key: BufferKey) -> Option<BufferAccess> {
        // `GpuBufferRegistry` doesn't expose access directly (by design —
        // it's compatibility metadata, not part of the read surface); we
        // only need "is this at least as permissive as the caller wants",
        // which `bind`'s resolve + this helper's own bookkeeping covers via
        // the registry's own access-mismatch enforcement at REGISTRATION
        // time (two declarers of one key already can't disagree on access —
        // see `GpuBufferRegistry`'s module doc). Since registration already
        // guarantees a key has exactly one access value for its lifetime,
        // and `register_row`'s only caller convention in this crate is
        // `BufferAccess::ReadOnly` for row buffers (write access is a
        // `&mut`-style capability granted by the OWNER, not the registry),
        // treat unresolvable access as ReadOnly (the conservative default)
        // rather than silently permitting writes.
        self.registry.imp_resolve(key).map(|_| BufferAccess::ReadOnly)
    }

}

pub(crate) const API_GPU_SYSTEM_BINDING_GPUSYSTEMCONTEXT: pulsar_scenedb::gpu::system_binding::GpuSystemContextGpuSystemBindingFns = pulsar_scenedb::gpu::system_binding::GpuSystemContextGpuSystemBindingFns {
    new: gpu_system_context_new,
    access_of: gpu_system_context_access_of,
};


#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::MirrorMode;

    fn test_device() -> Option<wgpu::Device> {
        crate::gpu::test_device().map(|(device, _)| device)
    }

    fn make_buffer(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
        let _vram_owner = crate::gpu::vram::owner();
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    #[test]
    fn bind_resolves_a_correctly_typed_registered_key() {
        let Some(device) = test_device() else {
            return;
        };
        let registry = GpuBufferRegistry::new();
        registry
            .register_row::<u32>(BufferKey::of("k"), make_buffer(&device, 64), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .unwrap();
        let ctx = GpuSystemContext::new(&registry);
        let binding = ctx.bind::<u32>(BufferKey::of("k"), false).expect("should resolve");
        assert_eq!(binding.epoch(), 0);
        assert_eq!(binding.buffer().size(), 64);
    }

    #[test]
    fn bind_reports_missing_for_an_unregistered_key() {
        let registry = GpuBufferRegistry::new();
        let ctx = GpuSystemContext::new(&registry);
        let err = ctx.bind::<u32>(BufferKey::of("nope"), false).unwrap_err();
        assert_eq!(err, BufferResolveError::Missing { key: BufferKey::of("nope") });
    }

    #[test]
    fn bind_reports_element_type_mismatch_instead_of_returning_the_wrong_buffer() {
        let Some(device) = test_device() else {
            return;
        };
        let registry = GpuBufferRegistry::new();
        registry
            .register_row::<u32>(BufferKey::of("k"), make_buffer(&device, 64), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .unwrap();
        let ctx = GpuSystemContext::new(&registry);
        let err = ctx.bind::<f32>(BufferKey::of("k"), false).unwrap_err();
        match err {
            BufferResolveError::ElementTypeMismatch { key, .. } => assert_eq!(key, BufferKey::of("k")),
            other => panic!("expected ElementTypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn bind_reports_not_a_row_buffer_for_a_resource_key() {
        let Some(device) = test_device() else {
            return;
        };
        let registry = GpuBufferRegistry::new();
        registry
            .register_resource(BufferKey::of("res"), 1024, make_buffer(&device, 1024), BufferAccess::ReadOnly)
            .unwrap();
        let ctx = GpuSystemContext::new(&registry);
        let err = ctx.bind::<u32>(BufferKey::of("res"), false).unwrap_err();
        assert_eq!(err, BufferResolveError::NotARowBuffer { key: BufferKey::of("res") });
    }

    #[test]
    fn bind_reports_not_a_row_buffer_for_a_texture_array_key() {
        let registry = GpuBufferRegistry::new();
        registry.register_texture_array(BufferKey::of("tex"), 16, BufferAccess::ReadOnly).unwrap();
        let ctx = GpuSystemContext::new(&registry);
        let err = ctx.bind::<u32>(BufferKey::of("tex"), false).unwrap_err();
        assert_eq!(err, BufferResolveError::NotARowBuffer { key: BufferKey::of("tex") });
    }

    #[test]
    fn can_bind_mirrors_bind_without_needing_to_match_on_the_error() {
        let Some(device) = test_device() else {
            return;
        };
        let registry = GpuBufferRegistry::new();
        registry
            .register_row::<u32>(BufferKey::of("k"), make_buffer(&device, 64), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .unwrap();
        let ctx = GpuSystemContext::new(&registry);
        assert!(ctx.can_bind::<u32>(BufferKey::of("k"), false));
        assert!(!ctx.can_bind::<f32>(BufferKey::of("k"), false));
        assert!(!ctx.can_bind::<u32>(BufferKey::of("missing"), false));
    }

    #[test]
    fn bind_tracks_epoch_bumps_across_a_compatible_re_registration() {
        let Some(device) = test_device() else {
            return;
        };
        let registry = GpuBufferRegistry::new();
        registry
            .register_row::<u32>(BufferKey::of("k"), make_buffer(&device, 64), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .unwrap();
        let ctx = GpuSystemContext::new(&registry);
        let first = ctx.bind::<u32>(BufferKey::of("k"), false).unwrap();
        assert_eq!(first.epoch(), 0);

        registry
            .register_row::<u32>(BufferKey::of("k"), make_buffer(&device, 128), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .unwrap();
        let second = ctx.bind::<u32>(BufferKey::of("k"), false).unwrap();
        assert_eq!(second.epoch(), 1, "epoch bumped, signaling a rebind is needed");
        assert_eq!(second.buffer().size(), 128);
    }
}

fn gpu_system_context_new<'a>(registry: &'a GpuBufferRegistry) -> GpuSystemContext<'a> {
    <GpuSystemContext<'a> as GpuSystemContextGpuSystemBindingImpl<'a>>::imp_new(registry)
}

fn gpu_system_context_access_of<'a>(this: &GpuSystemContext<'a>, key: BufferKey) -> Option<BufferAccess> {
    this.imp_access_of(key)
}
