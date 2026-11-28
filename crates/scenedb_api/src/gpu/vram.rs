//! How much of SceneDB's video memory holds live data.
//!
//! A device's allocator report says what every GPU allocation is called and
//! how large it is; only SceneDB knows how much of a pool it has handed out.
//! Every variable-length pool a store creates joins this process-wide list
//! (a weak reference, so a dropped pool leaves it), and [`vram_use`] reports
//! each one's capacity and live bytes under the label its buffer is allocated
//! with. Nothing runs until a tool asks.

#![allow(unused_imports)]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::Weak;

/// Opens the host's owner scope for SceneDB's GPU allocations: what it
/// returns is held while SceneDB creates a buffer or texture, and dropped
/// after. The engine installs one that names SceneDB as the owner in the
/// device's allocator report (wgpu's allocation owners); without one nothing
/// happens. SceneDB itself depends on no particular wgpu build for this.
pub type OwnerHook = fn() -> Box<dyn std::any::Any>;

/// One SceneDB GPU allocation: the label its buffer carries (the allocator
/// report's name for it), its size and how many of its bytes are live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VramUse {
    pub label: String,
    pub capacity_bytes: u64,
    pub used_bytes: u64,
}

/// Something SceneDB allocated on the GPU that can say how full it is.
#[doc(hidden)] pub trait VramUser: Send + Sync {
    fn vram_use(&self) -> VramUse;
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuVramFreeFns via (crate::boundary::api().gpu_vram_free);
    free {
        /// Install the owner hook (the first call wins).
        pub fn set_owner_hook(hook: OwnerHook);
        /// The owner scope every SceneDB allocation is made in: hold the guard
        /// across the `create_buffer`/`create_texture` call.
        #[doc(hidden)]
        pub fn owner() -> Option<Box<dyn std::any::Any>>;
        /// Add `user` to what [`vram_use`] reports while it lives.
        #[doc(hidden)]
        pub fn track(user: Weak<dyn VramUser>);
        /// Every live SceneDB pool's capacity and live bytes. Takes each pool's read
        /// lock briefly; call it at a tool's pace, not per frame.
        pub fn vram_use() -> Vec<VramUse>;
    }
}
