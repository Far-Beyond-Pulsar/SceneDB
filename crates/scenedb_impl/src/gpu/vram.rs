//! How much of SceneDB's video memory holds live data.
//!
//! A device's allocator report says what every GPU allocation is called and
//! how large it is; only SceneDB knows how much of a pool it has handed out.
//! Every variable-length pool a store creates joins this process-wide list
//! (a weak reference, so a dropped pool leaves it), and [`vram_use`] reports
//! each one's capacity and live bytes under the label its buffer is allocated
//! with. Nothing runs until a tool asks.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::vram::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::{Mutex, OnceLock, Weak};



static OWNER_HOOK: OnceLock<OwnerHook> = OnceLock::new();

/// Install the owner hook (the first call wins).
pub fn set_owner_hook(hook: OwnerHook) {
    let _ = OWNER_HOOK.set(hook);
}

/// The owner scope every SceneDB allocation is made in: hold the guard
/// across the `create_buffer`/`create_texture` call.
pub(crate) fn owner() -> Option<Box<dyn std::any::Any>> {
    OWNER_HOOK.get().map(|hook| hook())
}





static USERS: Mutex<Vec<Weak<dyn VramUser>>> = Mutex::new(Vec::new());

/// Add `user` to what [`vram_use`] reports while it lives.
pub(crate) fn track(user: Weak<dyn VramUser>) {
    if let Ok(mut users) = USERS.lock() {
        users.retain(|user| user.strong_count() > 0);
        users.push(user);
    }
}

/// Every live SceneDB pool's capacity and live bytes. Takes each pool's read
/// lock briefly; call it at a tool's pace, not per frame.
pub fn vram_use() -> Vec<VramUse> {
    let users: Vec<_> = match USERS.lock() {
        Ok(mut users) => {
            users.retain(|user| user.strong_count() > 0);
            users.clone()
        }
        Err(_) => return Vec::new(),
    };
    users
        .iter()
        .filter_map(Weak::upgrade)
        .map(|user| user.vram_use())
        .collect()
}

pub(crate) const API_GPU_VRAM_FREE: pulsar_scenedb::gpu::vram::GpuVramFreeFns = pulsar_scenedb::gpu::vram::GpuVramFreeFns {
    set_owner_hook,
    owner,
    track,
    vram_use,
};
