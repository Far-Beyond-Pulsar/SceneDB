#![allow(unused_imports)]
use std::collections::VecDeque;
use std::io::Read;
use std::io::Write;
use std::net::Ipv4Addr;
use std::net::SocketAddrV4;
use std::net::TcpStream;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::thread;
use std::thread::JoinHandle;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;
use serde::Serialize;
use crate::cell::CellStorage;
use crate::cell_type::RegisteredCellType;
use crate::component::ComponentId;
use crate::gpu::CellId;
use crate::gpu::GpuBufferDispatch;
use crate::gpu::SceneGpuStore;
use crate::gpu::TextureStore;
use crate::page::Pod;
use crate::token::TypeToken;

/// Complete snapshot of SceneDB state, collected from the main thread
/// and served to HTTP clients by the background telemetry server.
#[derive(Clone, Serialize)]
pub struct TelemetrySnapshot {
    /// Per-cell storage data (from CellStorage).
    pub cells: Vec<CellSnapshot>,
    /// GPU store metadata (from SceneGpuStore).
    pub gpu: GpuSnapshot,
    /// Registered component types → column layouts.
    pub schema: Vec<TypeSchema>,
    /// Row pool + slot pool status.
    pub pools: PoolSnapshot,
}

#[derive(Clone, Serialize)]
pub struct CellSnapshot {
    pub id: u32,
    pub rows_in_use: u32,
    pub capacity: u32,
    pub user_column_count: usize,
    /// Token→column index map for Pod columns.
    pub pod_columns: Vec<(u32, usize)>,
    /// Generic column type IDs → column index.
    pub generic_columns: Vec<(String, usize)>,
    /// Pod column data: component_id → rows of raw hex bytes.
    pub pod_data: Vec<ColumnData>,
    /// Slot column (one u32 per row).
    pub slot_column: Vec<u32>,
    /// Liveness mask: rows 0..rows_in_use, packed bits.
    pub liveness_bits: Vec<u64>,
    /// Registered cell type name, if available.
    pub cell_type_name: String,
}

#[derive(Clone, Serialize)]
pub struct ColumnData {
    pub component_id: u32,
    pub element_size: usize,
    /// Hex-encoded raw bytes, row-major: [row0_bytes, row1_bytes, ...]
    pub rows_hex: Vec<String>,
}

#[derive(Clone, Serialize)]
pub struct GpuSnapshot {
    pub gen_writes: u64,
    pub sync_ranges: u64,
    pub sync_bytes: u64,
    pub write_ops: u64,
    pub buffers: Vec<GpuBufferSnapshot>,
    pub registry_buffers: Vec<GpuRegistryBufferSnapshot>,
    pub textures: Vec<GpuTextureSnapshot>,
    /// Per-cell GPU state (dirty column counts, pending retires).
    pub cell_gpu_states: Vec<CellGpuSnapshot>,
}

#[derive(Clone, Serialize)]
pub struct GpuBufferSnapshot {
    pub component_id: u32,
    pub element_size: usize,
    pub capacity: u32,
}

#[derive(Clone, Serialize)]
pub struct GpuTextureSnapshot {
    pub slot: usize,
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub format: String,
    pub usage: String,
}

#[derive(Clone, Serialize)]
pub struct GpuRegistryBufferSnapshot {
    pub name: String,
    pub kind: String,
    pub element_size: usize,
    pub capacity_bytes: Option<u64>,
    pub epoch: Option<u64>,
    pub access: String,
    pub mirror_mode: Option<String>,
    pub element_type_name: Option<String>,
    pub cells: Vec<GpuCellSnapshot>,
    pub cells_truncated: bool,
    pub raw_chunks: Vec<GpuRawChunkSnapshot>,
}

# [derive(Clone, Serialize)]
pub struct GpuRawChunkSnapshot {
    pub offset: u64,
    pub bytes_hex: String,
}

#[derive(Clone, Serialize)]
pub struct GpuCellSnapshot {
    pub index: u32,
    pub bytes_hex: String,
    pub reflected: serde_json::Value,
}

# [derive(Clone, Serialize)]
pub struct CellGpuSnapshot {
    pub id: u32,
    pub class: usize,
    pub row_base: u32,
    pub slot_base: u32,
    pub slot_capacity: u32,
    pub dirty_column_count: usize,
    pub pending_retire_count: usize,
    pub alive: bool,
}

#[derive(Clone, Serialize)]
pub struct TypeSchema {
    pub component_id: u32,
    pub type_name: String,
    pub size: usize,
    pub align: usize,
}

#[derive(Clone, Serialize)]
pub struct PoolSnapshot {
    pub row: Vec<PoolInfo>,
    pub slot: Vec<PoolInfo>,
}

#[derive(Clone, Serialize)]
pub struct PoolInfo {
    pub region_size: u32,
    pub total: u32,
    pub free: u32,
}

#[derive(Clone, Serialize)]
pub struct QueryLogEntry {
    pub timestamp_ms: u64,
    pub query_type: String,
    pub cell_id: u32,
    pub duration_ns: u64,
    pub rows_returned: u32,
    pub total_rows: u32,
    pub args: String,
}

#[derive(Clone, Serialize)]
pub struct FrequentQuery {
    pub query_type: String,
    pub cell_id: u32,
    pub count: u64,
    pub avg_duration_ns: u64,
}

pub struct QueryLog {
    #[doc(hidden)] pub entries: Mutex<VecDeque<QueryLogEntry>>,
    #[doc(hidden)] pub max_entries: usize,
}

impl QueryLog {
    pub const fn new(max_entries: usize) -> Self {
        Self {
            entries: Mutex::new(VecDeque::new()),
            max_entries,
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct QueryLogTelemetryFns via (crate::boundary::api().telemetry_querylog);
    impl QueryLog {
        pub fn log(&self, entry: QueryLogEntry);
        pub fn recent(&self, n: usize) -> Vec<QueryLogEntry>;
        pub fn frequent(&self, n: usize) -> Vec<FrequentQuery>;
    }
}

/// Queries taking longer than this (in ns) are logged to `SLOW_QUERY_LOG`.
pub const SLOW_QUERY_THRESHOLD_NS: u64 = 200_000;

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TelemetrySnapshotTelemetryFns via (crate::boundary::api().telemetry_telemetrysnapshot);
    impl TelemetrySnapshot {
        /// Collect a cells-only snapshot without GPU data.
        /// Useful for demos and testing where no GPU store exists.
        pub fn from_cells(cells: &[(u32, &CellStorage)]) -> TelemetrySnapshot;
        /// Collect a full snapshot from GPU store + cell storage pairs.
        pub fn collect(store: &SceneGpuStore, cells: &[(CellId, &CellStorage)]) -> TelemetrySnapshot;
    }
}

/// Background HTTP server that serves SceneDB telemetry snapshots.
///
/// The main thread pushes snapshots via [`push_snapshot`], and the server
/// thread serves the latest snapshot to HTTP clients on the given port.
pub struct TelemetryServer {
    #[doc(hidden)] pub handle: Option<JoinHandle<()>>,
    #[doc(hidden)] pub shutdown: Arc<AtomicBool>,
    #[doc(hidden)] pub latest: Arc<Mutex<Option<TelemetrySnapshot>>>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TelemetryServerTelemetryFns via (crate::boundary::api().telemetry_telemetryserver);
    impl TelemetryServer {
        /// Start the telemetry HTTP server on `port` in a background thread.
        pub fn start(port: u16) -> std::io::Result<TelemetryServer>;
        /// Push a fresh snapshot for the server to serve.
        /// Call this from the main thread at frame boundaries or on demand.
        pub fn push_snapshot(&self, snap: TelemetrySnapshot);
        /// Signal the server thread to shut down and wait for it.
        pub fn shutdown(&mut self);
    }
}

impl Drop for TelemetryServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TelemetryFreeFns via (crate::boundary::api().telemetry_free);
    free {
        pub fn log_query(query_type: &str, cell_id: u32, duration_ns: u64, rows_returned: u32, total_rows: u32, args: &str);
        pub fn collect_gpu_snapshot_metadata(store: &SceneGpuStore, texture_store: Option<&TextureStore>) -> GpuSnapshot;
        pub fn collect_gpu_snapshot(store: &SceneGpuStore, texture_store: Option<&TextureStore>) -> GpuSnapshot;
        pub fn collect_pool_snapshot(store: &SceneGpuStore) -> PoolSnapshot;
    }
}

/// A query log the implementation holds, used like the `static` it stands for: `QUERY_LOG.recent(100)`.
pub struct QueryLogRef(#[doc(hidden)] pub fn() -> &'static QueryLog);

impl std::ops::Deref for QueryLogRef {
    type Target = QueryLog;
    #[inline]
    fn deref(&self) -> &QueryLog {
        (self.0)()
    }
}

/// The most recent queries.
pub const QUERY_LOG: QueryLogRef = QueryLogRef(query_log);

/// The queries that were slow.
pub const SLOW_QUERY_LOG: QueryLogRef = QueryLogRef(slow_query_log);

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TelemetryLogFns via (crate::boundary::api().telemetry_logs);
    free {
        #[doc(hidden)]
        pub fn query_log() -> &'static QueryLog;
        #[doc(hidden)]
        pub fn slow_query_log() -> &'static QueryLog;
    }
}
