#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::tracker::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;



pub(crate) trait SubmissionTrackerGpuTrackerImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_next_serial(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_signal_submitted(&self, queue: &wgpu::Queue, serial: u64);
    #[allow(dead_code, clippy::all)]
    fn imp_completed(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_force_complete(&self, serial: u64);
}

impl SubmissionTrackerGpuTrackerImpl for SubmissionTracker {
     fn imp_new() -> Self {
        Self { next: AtomicU64::new(1), completed: Arc::new(AtomicU64::new(0)) }
    }

    /// Reserve the serial for the next submission batch.
     fn imp_next_serial(&self) -> u64 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    /// Register completion for work submitted up to `serial`. The queue
    /// timeline is FIFO: when this callback fires, all work ≤ serial is done.
    ///
    /// Must be called only after the work for `serial` has been submitted —
    /// signaling first completes the watermark early and breaks C6.
     fn imp_signal_submitted(&self, queue: &wgpu::Queue, serial: u64) {
        let completed = Arc::clone(&self.completed);
        queue.on_submitted_work_done(move || {
            completed.fetch_max(serial, Ordering::AcqRel);
        });
    }

    /// Highest serial confirmed complete by the GPU.
     fn imp_completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    /// Test hook: the controllable completion signal (design §9) standing in
    /// for real GPU timing in retirement-invariant tests.
    #[doc(hidden)]
     fn imp_force_complete(&self, serial: u64) {
        self.completed.fetch_max(serial, Ordering::AcqRel);
    }

}

pub(crate) const API_GPU_TRACKER_SUBMISSIONTRACKER: pulsar_scenedb::gpu::tracker::SubmissionTrackerGpuTrackerFns = pulsar_scenedb::gpu::tracker::SubmissionTrackerGpuTrackerFns {
    new: <SubmissionTracker as SubmissionTrackerGpuTrackerImpl>::imp_new,
    next_serial: <SubmissionTracker as SubmissionTrackerGpuTrackerImpl>::imp_next_serial,
    signal_submitted: <SubmissionTracker as SubmissionTrackerGpuTrackerImpl>::imp_signal_submitted,
    completed: <SubmissionTracker as SubmissionTrackerGpuTrackerImpl>::imp_completed,
    force_complete: <SubmissionTracker as SubmissionTrackerGpuTrackerImpl>::imp_force_complete,
};



