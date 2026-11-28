#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::context::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::Arc;



pub(crate) trait EngineGpuContextGpuContextImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self;
}

impl EngineGpuContextGpuContextImpl for EngineGpuContext {
     fn imp_new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self { device, queue }
    }

}

pub(crate) const API_GPU_CONTEXT_ENGINEGPUCONTEXT: pulsar_scenedb::gpu::context::EngineGpuContextGpuContextFns = pulsar_scenedb::gpu::context::EngineGpuContextGpuContextFns {
    new: <EngineGpuContext as EngineGpuContextGpuContextImpl>::imp_new,
};

