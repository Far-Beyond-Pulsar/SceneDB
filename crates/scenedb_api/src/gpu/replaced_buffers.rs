//! Who is told when a growth or shrink replaces a buffer.
//!
//! wgpu keeps a buffer's memory while anything refers to it, and a renderer
//! holds bind groups over scene buffers from frame to frame: a pass that has
//! nothing to do for a while keeps the last one it bound. While a level loads,
//! each such pass could hold another generation of a pool that grew, all of
//! them together several times the pool. So whoever keeps bind groups takes the
//! news here and drops those over the replaced buffer at once, drawing or not;
//! the old buffer then goes with the GPU work that still uses it.

use std::sync::PoisonError;

/// Told of a buffer that no resolve returns any more. Runs on the thread that
/// grew it, with the buffer's owner locked: it drops references and asks
/// nothing of the owner.
pub type ReplacedHook = fn(&wgpu::Buffer);

/// Calls `hook` for every buffer replaced from now on. A second registration
/// of the same function does nothing.
pub fn on_buffer_replaced(hook: ReplacedHook) {
    let mut hooks = hooks().lock().unwrap_or_else(PoisonError::into_inner);
    if !hooks.iter().any(|known| std::ptr::fn_addr_eq(*known, hook)) {
        hooks.push(hook);
    }
}

/// `old` was replaced, and its owner lets go of it here.
pub(crate) fn replaced(old: wgpu::Buffer) {
    let hooks = hooks()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    for hook in hooks {
        hook(&old);
    }
}

fn hooks() -> &'static std::sync::Mutex<Vec<ReplacedHook>> {
    &(crate::runtime::runtime().asset_registries)().replaced_buffer_hooks
}
