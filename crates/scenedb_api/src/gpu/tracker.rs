#![allow(unused_imports)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Monotonic submission serials + completion watermark (C6). Frame-counter
/// arithmetic is forbidden (spec §20.1): completion is only ever inferred
/// from `Queue::on_submitted_work_done`.
pub struct SubmissionTracker {
    #[doc(hidden)] pub next: AtomicU64,
    #[doc(hidden)] pub completed: Arc<AtomicU64>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SubmissionTrackerGpuTrackerFns via (crate::boundary::api().gpu_tracker_submissiontracker);
    impl SubmissionTracker {
        pub fn new() -> SubmissionTracker;
        /// Reserve the serial for the next submission batch.
        pub fn next_serial(&self) -> u64;
        /// Register completion for work submitted up to `serial`. The queue
        /// timeline is FIFO: when this callback fires, all work ≤ serial is done.
        ///
        /// Must be called only after the work for `serial` has been submitted —
        /// signaling first completes the watermark early and breaks C6.
        pub fn signal_submitted(&self, queue: &wgpu::Queue, serial: u64);
        /// Highest serial confirmed complete by the GPU.
        pub fn completed(&self) -> u64;
        /// Test hook: the controllable completion signal (design §9) standing in
        /// for real GPU timing in retirement-invariant tests.
        #[doc(hidden)]
        pub fn force_complete(&self, serial: u64);
    }
}

impl Default for SubmissionTracker {
    fn default() -> Self {
        Self::new()
    }
}
