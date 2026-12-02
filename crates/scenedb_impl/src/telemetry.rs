#[allow(unused_imports)]
pub use pulsar_scenedb::telemetry::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use socket2::{Domain, Protocol, Socket, Type};

use serde::Serialize;

use crate::cell::CellStorage;
use crate::cell_type::RegisteredCellType;
use crate::component::ComponentId;
use crate::gpu::{CellId, GpuBufferDispatch, SceneGpuStore, TextureStore};
use crate::page::Pod;
use crate::token::TypeToken;

// ── Telemetry data types ──────────────────────────────────────────────────


























// ── Query log ─────────────────────────────────────────────────────────────
// Lock-free ring buffer for tracking recent spatial queries.
// Enabled only when `telemetry` feature is active; zero-cost when disabled.







pub(crate) trait QueryLogTelemetryImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_log(&self, entry: QueryLogEntry);
    #[allow(dead_code, clippy::all)]
    fn imp_recent(&self, n: usize) -> Vec<QueryLogEntry>;
    #[allow(dead_code, clippy::all)]
    fn imp_frequent(&self, n: usize) -> Vec<FrequentQuery>;
}

impl QueryLogTelemetryImpl for QueryLog {
     fn imp_log(&self, entry: QueryLogEntry) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.push_back(entry);
            while entries.len() > self.max_entries {
                entries.pop_front();
            }
        }
    }

     fn imp_recent(&self, n: usize) -> Vec<QueryLogEntry> {
        self.entries
            .lock()
            .unwrap()
            .iter()
            .rev()
            .take(n)
            .cloned()
            .collect()
    }

     fn imp_frequent(&self, n: usize) -> Vec<FrequentQuery> {
        use std::collections::HashMap;
        let entries = self.entries.lock().unwrap();
        let mut counts: HashMap<(&str, u32), (u64, u64)> = HashMap::new();
        for e in entries.iter() {
            let key = (e.query_type.as_str(), e.cell_id);
            let (count, total_dur) = counts.entry(key).or_insert((0, 0));
            *count += 1;
            *total_dur += e.duration_ns;
        }
        let mut result: Vec<FrequentQuery> = counts
            .into_iter()
            .map(|((qtype, cid), (count, total_dur))| FrequentQuery {
                query_type: qtype.to_string(),
                cell_id: cid,
                count,
                avg_duration_ns: total_dur / count,
            })
            .collect();
        result.sort_by(|a, b| b.count.cmp(&a.count));
        result.truncate(n);
        result
    }

}

pub(crate) const API_TELEMETRY_QUERYLOG: pulsar_scenedb::telemetry::QueryLogTelemetryFns = pulsar_scenedb::telemetry::QueryLogTelemetryFns {
    log: <QueryLog as QueryLogTelemetryImpl>::imp_log,
    recent: <QueryLog as QueryLogTelemetryImpl>::imp_recent,
    frequent: <QueryLog as QueryLogTelemetryImpl>::imp_frequent,
};


pub static QUERY_LOG: LazyLock<QueryLog> = LazyLock::new(|| QueryLog::new(4096));

/// Separate ring buffer for queries exceeding the slow threshold.
/// Stores fewer entries since these are notable outliers.
pub static SLOW_QUERY_LOG: LazyLock<QueryLog> = LazyLock::new(|| QueryLog::new(500));



pub fn log_query(query_type: &str, cell_id: u32, duration_ns: u64, rows_returned: u32, total_rows: u32, args: &str) {
    let timestamp_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let entry = QueryLogEntry {
        timestamp_ms,
        query_type: query_type.to_string(),
        cell_id,
        duration_ns,
        rows_returned,
        total_rows,
        args: args.to_string(),
    };
    QUERY_LOG.imp_log(entry.clone());
    if duration_ns > SLOW_QUERY_THRESHOLD_NS {
        SLOW_QUERY_LOG.imp_log(entry);
    }
}

// ── Snapshot collection ───────────────────────────────────────────────────

pub fn collect_gpu_snapshot_metadata(store: &SceneGpuStore, texture_store: Option<&TextureStore>) -> GpuSnapshot {
    GpuSnapshot {
        gen_writes: store.imp_generation_write_count(),
        sync_ranges: 0,
        sync_bytes: 0,
        write_ops: 0,
        buffers: store.telemetry_gpu_buffers().iter().map(|(id, buf)| GpuBufferSnapshot {
            component_id: id.0,
            element_size: buf.element_size(),
            capacity: buf.capacity(),
        }).collect(),
        registry_buffers: store.buffer_registry().imp_telemetry_entries().into_iter().map(|(key, kind, element_size, access, mirror_mode, capacity_bytes, epoch)| {
            GpuRegistryBufferSnapshot {
                name: key.as_str().to_owned(),
                kind: kind.to_owned(),
                element_size,
                capacity_bytes,
                epoch,
                access: format!("{access:?}"),
                mirror_mode: mirror_mode.map(|mode| format!("{mode:?}")),
                element_type_name: None,
                cells: Vec::new(),
                cells_truncated: false,
                raw_chunks: Vec::new(),
            }
        }).collect(),
        textures: texture_store.map(|textures| {
            (1..textures.id_count()).filter_map(|id| textures.imp_handle_of(id).and_then(|handle| textures.imp_texture(handle)).map(|texture| GpuTextureSnapshot {
                slot: id as usize,
                width: texture.width(),
                height: texture.height(),
                depth_or_array_layers: texture.depth_or_array_layers(),
                mip_level_count: texture.mip_level_count(),
                sample_count: texture.sample_count(),
                format: format!("{:?}", texture.format()),
                usage: format!("{:?}", texture.usage()),
            })).collect()
        }).unwrap_or_default(),
        cell_gpu_states: store.telemetry_cells().iter().enumerate().map(|(i, c)| match c {
            Some(state) => CellGpuSnapshot {
                id: i as u32,
                class: state.class,
                row_base: state.row_base,
                slot_base: state.slot_base,
                slot_capacity: state.slot_capacity,
                dirty_column_count: state.dirty_columns.iter().filter(|m| m.is_some()).count(),
                pending_retire_count: state.pending.len(),
                alive: true,
            },
            None => CellGpuSnapshot {
                id: i as u32,
                class: 0,
                row_base: 0,
                slot_base: 0,
                slot_capacity: 0,
                dirty_column_count: 0,
                pending_retire_count: 0,
                alive: false,
            },
        }).collect(),
    }
}
pub fn collect_gpu_snapshot(store: &SceneGpuStore, texture_store: Option<&TextureStore>) -> GpuSnapshot {
    GpuSnapshot {
        gen_writes: store.imp_generation_write_count(),
        sync_ranges: 0,
        sync_bytes: 0,
        write_ops: 0,
        buffers: store
            .telemetry_gpu_buffers()
            .iter()
            .map(|(id, buf)| GpuBufferSnapshot {
                component_id: id.0,
                element_size: buf.element_size(),
                capacity: buf.capacity(),
            })
            .collect(),
        registry_buffers: store
            .buffer_registry()
            .imp_telemetry_entries()
            .into_iter()
            .map(|(key, kind, element_size, access, mirror_mode, capacity_bytes, epoch)| {
                let device = store.imp_device_arc();
                let inspected = store.buffer_registry().imp_inspect_rows(
                    &device,
                    store.queue(),
                    key,
                    4 * 1024 * 1024,
                );
                let raw_chunks = store.buffer_registry().imp_inspect_bytes(&device, store.queue(), key, 4 * 1024 * 1024);
                let (element_type_name, cells, cells_truncated) = inspected
                    .map(|(type_name, cells, truncated)| (
                        type_name.map(str::to_owned),
                        cells.into_iter().map(|(index, bytes_hex, reflected)| GpuCellSnapshot {
                            index,
                            bytes_hex,
                            reflected,
                        }).collect(),
                        truncated,
                    ))
                    .unwrap_or((None, Vec::new(), false));
                GpuRegistryBufferSnapshot {
                    name: key.as_str().to_owned(),
                    kind: kind.to_owned(),
                    element_size,
                    capacity_bytes,
                    epoch,
                    access: format!("{access:?}"),
                    mirror_mode: mirror_mode.map(|mode| format!("{mode:?}")),
                    element_type_name,
                    cells,
                    cells_truncated,
                    raw_chunks: raw_chunks.into_iter().map(|(offset, bytes_hex)| GpuRawChunkSnapshot { offset, bytes_hex }).collect(),
                }
            })
            .collect(),
        textures: texture_store
            .map(|textures| {
                (1..textures.id_count())
                    .filter_map(|id| textures.imp_handle_of(id).and_then(|handle| textures.imp_texture(handle)).map(|texture| GpuTextureSnapshot {
                        slot: id as usize,
                        width: texture.width(),
                        height: texture.height(),
                        depth_or_array_layers: texture.depth_or_array_layers(),
                        mip_level_count: texture.mip_level_count(),
                        sample_count: texture.sample_count(),
                        format: format!("{:?}", texture.format()),
                        usage: format!("{:?}", texture.usage()),
                    }))
                    .collect()
            })
            .unwrap_or_default(),        cell_gpu_states: store
            .telemetry_cells()
            .iter()
            .enumerate()
            .map(|(i, c)| match c {
                Some(state) => CellGpuSnapshot {
                    id: i as u32,
                    class: state.class,
                    row_base: state.row_base,
                    slot_base: state.slot_base,
                    slot_capacity: state.slot_capacity,
                    dirty_column_count: state.dirty_columns.iter().filter(|m| m.is_some()).count(),
                    pending_retire_count: state.pending.len(),
                    alive: true,
                },
                None => CellGpuSnapshot {
                    id: i as u32,
                    class: 0,
                    row_base: 0,
                    slot_base: 0,
                    slot_capacity: 0,
                    dirty_column_count: 0,
                    pending_retire_count: 0,
                    alive: false,
                },
            })
            .collect(),
    }
}

pub fn collect_pool_snapshot(store: &SceneGpuStore) -> PoolSnapshot {
    PoolSnapshot {
        row: store
            .telemetry_row_pools()
            .iter()
            .map(|p| PoolInfo {
                region_size: p.region_size(),
                total: p.total_regions(),
                free: p.free_count(),
            })
            .collect(),
        slot: store
            .telemetry_slot_pools()
            .iter()
            .map(|p| PoolInfo {
                region_size: p.region_size(),
                total: p.total_regions(),
                free: p.free_count(),
            })
            .collect(),
    }
}

fn collect_schema_snapshot() -> Vec<TypeSchema> {
    // Schemas are derived from TypeToken registrations, which are lazy.
    // For now return an empty list; a future iteration can maintain a
    // global registry of registered types accessible by ComponentId.
    Vec::new()
}

fn collect_cell_snapshot(id: u32, cell: &CellStorage) -> CellSnapshot {
    let rows = cell.rows_in_use();
    let capacity = cell.capacity();
    let user_cols = cell.user_column_count();

    // Pod columns: token_index maps ComponentId → user-col index.
    let pod_columns: Vec<(u32, usize)> = cell
        .token_index_slice()
        .iter()
        .map(|(cid, idx)| (cid.0, *idx))
        .collect();

    // Generic columns.
    let generic_columns: Vec<(String, usize)> = cell
        .generic_token_index_slice()
        .iter()
        .map(|(cid, _, idx)| (format!("{:?}", cid), *idx))
        .collect();

    // Pod column data: dump raw bytes per column.
    let mut pod_data: Vec<ColumnData> = Vec::new();
    for (cid, col_idx) in cell.token_index_slice() {
        let element_size = cell.column_size_pub(*col_idx + 1) as usize;
        let mut rows_hex: Vec<String> = Vec::new();
        for row in 0..rows {
            let raw = cell.imp_column_raw_bytes(*cid).unwrap_or(&[]);
            let row_start = row as usize * element_size;
            if row_start + element_size <= raw.len() {
                rows_hex.push(hex_encode(&raw[row_start..row_start + element_size]));
            }
        }
        pod_data.push(ColumnData {
            component_id: cid.0,
            element_size,
            rows_hex,
        });
    }

    // Slot column.
    let slot_col = cell.slot_column();
    let slot_column: Vec<u32> = slot_col.iter().copied().collect();

    // Liveness mask.
    let liveness = cell.liveness();
    let liveness_words = (rows as usize + 63) / 64;
    let liveness_bits: Vec<u64> = (0..liveness_words)
        .map(|w| {
            let mut bits = 0u64;
            for b in 0..64.min(rows as usize - w * 64) {
                if liveness.imp_is_live((w * 64 + b) as u32) {
                    bits |= 1u64 << b;
                }
            }
            bits
        })
        .collect();

    CellSnapshot {
        id,
        rows_in_use: rows,
        capacity,
        user_column_count: user_cols,
        pod_columns,
        generic_columns,
        pod_data,
        slot_column,
        liveness_bits,
        cell_type_name: String::new(),
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(hex_char(b >> 4));
        s.push(hex_char(b & 0xf));
    }
    s
}

fn hex_char(v: u8) -> char {
    if v < 10 {
        (b'0' + v) as char
    } else {
        (b'a' + v - 10) as char
    }
}

pub(crate) trait TelemetrySnapshotTelemetryImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_from_cells(cells: &[(u32, &CellStorage)]) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_collect(store: &SceneGpuStore, cells: &[(CellId, &CellStorage)]) -> Self;
}

impl TelemetrySnapshotTelemetryImpl for TelemetrySnapshot {
    /// Collect a cells-only snapshot without GPU data.
    /// Useful for demos and testing where no GPU store exists.
     fn imp_from_cells(cells: &[(u32, &CellStorage)]) -> Self {
        let cell_snapshots: Vec<CellSnapshot> = cells
            .iter()
            .map(|(id, cell)| collect_cell_snapshot(*id, cell))
            .collect();
        TelemetrySnapshot {
            cells: cell_snapshots,
            gpu: GpuSnapshot {
                gen_writes: 0,
                sync_ranges: 0,
                sync_bytes: 0,
                write_ops: 0,
                buffers: Vec::new(),
                registry_buffers: Vec::new(),
                textures: Vec::new(),
                cell_gpu_states: Vec::new(),
            },
            schema: Vec::new(),
            pools: PoolSnapshot {
                row: Vec::new(),
                slot: Vec::new(),
            },
        }
    }

    /// Collect a full snapshot from GPU store + cell storage pairs.
     fn imp_collect(store: &SceneGpuStore, cells: &[(CellId, &CellStorage)]) -> Self {
        let gpu = collect_gpu_snapshot(store, None);
        let pools = collect_pool_snapshot(store);
        let schema = collect_schema_snapshot();

        let mut cell_snapshots: Vec<CellSnapshot> = Vec::new();
        for (id, cell) in cells {
            cell_snapshots.push(collect_cell_snapshot(id.0, cell));
        }

        TelemetrySnapshot {
            cells: cell_snapshots,
            gpu,
            schema,
            pools,
        }
    }

}

pub(crate) const API_TELEMETRY_TELEMETRYSNAPSHOT: pulsar_scenedb::telemetry::TelemetrySnapshotTelemetryFns = pulsar_scenedb::telemetry::TelemetrySnapshotTelemetryFns {
    from_cells: <TelemetrySnapshot as TelemetrySnapshotTelemetryImpl>::imp_from_cells,
    collect: <TelemetrySnapshot as TelemetrySnapshotTelemetryImpl>::imp_collect,
};


// ── Expose column_size on CellStorage for telemetry ───────────────────────
// (column_size is already pub(crate) — we make it crate-visible for telemetry)

// ── HTTP response helpers ─────────────────────────────────────────────────

struct HttpResponse {
    status: &'static str,
    body: String,
}

fn json_response(data: &impl Serialize) -> HttpResponse {
    match serde_json::to_string_pretty(data) {
        Ok(body) => HttpResponse {
            status: "200 OK",
            body,
        },
        Err(e) => HttpResponse {
            status: "500 Internal Server Error",
            body: format!("{{\"error\":\"serialization failed: {}\"}}", e),
        },
    }
}

fn error_response(status: &'static str, msg: &str) -> HttpResponse {
    HttpResponse {
        status,
        body: format!("{{\"error\":\"{}\"}}", msg),
    }
}

// ── Route handlers ────────────────────────────────────────────────────────

fn handle_route(path: &str, snap: &TelemetrySnapshot) -> HttpResponse {
    match path {
        "/" | "/endpoints" => json_response(&ENDPOINTS),
        "/cells" => json_response(&snap.cells),
        "/gpu/buffers" => json_response(&snap.gpu.buffers),
        "/gpu" => json_response(&snap.gpu),
        "/pools" => json_response(&snap.pools),
        "/schema" => json_response(&snap.schema),
        "/stats" => {
            let alive = snap.cells.iter().filter(|c| c.rows_in_use > 0).count();
            json_response(&serde_json::json!({
                "cells": snap.cells.len(),
                "cells_alive": alive,
                "total_rows": snap.cells.iter().map(|c| c.rows_in_use as u64).sum::<u64>(),
                "gpu_buffers": snap.gpu.buffers.len(),
                "gen_writes": snap.gpu.gen_writes,
            }))
        }
        "/health" => HttpResponse {
            status: "200 OK",
            body: "{\"status\":\"ok\"}".into(),
        },
        "/queries/recent" => {
            json_response(&QUERY_LOG.imp_recent(100))
        }
        "/queries/frequent" => {
            json_response(&QUERY_LOG.imp_frequent(100))
        }
        "/queries/slow" => {
            json_response(&SLOW_QUERY_LOG.imp_recent(100))
        }
        _ if path.starts_with("/cells/") => {
            let rest = &path[7..];
            if let Some(cell_id_str) = rest.split('/').next() {
                if let Ok(id) = cell_id_str.parse::<u32>() {
                    if let Some(info) = snap.cells.iter().find(|c| c.id == id) {
                        // Check for sub-path: /cells/{id}/columns/{col}
                        if rest.contains("/columns/") {
                            let col_str = rest.split("/columns/").nth(1).unwrap_or("");
                            let col_idx: usize = col_str.parse().unwrap_or(usize::MAX);
                            let col = info.pod_data.iter().find(|c| c.component_id as usize == col_idx);
                            return match col {
                                Some(col) => json_response(col),
                                None => {
                                    // Try generic columns
                                    error_response("404 Not Found", &format!("column {} not found in cell {}", col_idx, id))
                                }
                            };
                        }
                        return json_response(info);
                    }
                    return error_response("404 Not Found", &format!("cell {} not found", id));
                }
            }
            error_response("400 Bad Request", "invalid path")
        }
        _ if path.starts_with("/query") => {
            // Parse query string: /query?cell=N&col=M&rows=start..end
            let query_part = path.split('?').nth(1).unwrap_or("");
            let params: std::collections::HashMap<&str, &str> = query_part
                .split('&')
                .filter_map(|kv| {
                    let mut parts = kv.splitn(2, '=');
                    Some((parts.next()?, parts.next()?))
                })
                .collect();

            let cell_id: u32 = params.get("cell").and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
            let col_id: u32 = params.get("col").and_then(|s| s.parse().ok()).unwrap_or(u32::MAX);
            let row_start: usize = params.get("start").and_then(|s| s.parse().ok()).unwrap_or(0);
            let row_end: usize = params.get("end").and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);

            let cell = match snap.cells.iter().find(|c| c.id == cell_id) {
                Some(c) => c,
                None => return error_response("404 Not Found", &format!("cell {} not found", cell_id)),
            };

            let col = match cell.pod_data.iter().find(|c| c.component_id == col_id) {
                Some(c) => c,
                None => return error_response("404 Not Found", &format!("column {} not found in cell {}", col_id, cell_id)),
            };

            let filtered: Vec<&str> = col.rows_hex[row_start..row_end.min(col.rows_hex.len())]
                .iter()
                .map(|s| s.as_str())
                .collect();

            json_response(&serde_json::json!({
                "cell": cell_id,
                "component_id": col_id,
                "element_size": col.element_size,
                "row_start": row_start,
                "row_end": row_start + filtered.len(),
                "rows": filtered,
            }))
        }
        _ => error_response("404 Not Found", "unknown endpoint"),
    }
}

const ENDPOINTS: &[(&str, &str)] = &[
    ("/", "this help"),
    ("/cells", "list all cells"),
    ("/cells/{id}", "cell detail"),
    ("/cells/{id}/columns/{component_id}", "column raw data"),
    ("/gpu", "GPU store state"),
    ("/gpu/buffers", "GPU buffer info"),
    ("/pools", "row and slot pool status"),
    ("/schema", "registered type schemas"),
    ("/stats", "telemetry counters"),
    ("/query?cell=N&col=M&start=R1&end=R2", "query raw row data"),
    ("/queries/recent", "recent 100 spatial queries"),
    ("/queries/frequent", "most frequent 100 queries"),
    ("/queries/slow", "slow queries (>200µs), last 100"),
    ("/health", "health check"),
];

// ── Connection handler ────────────────────────────────────────────────────

fn handle_connection(mut stream: TcpStream, snap: &TelemetrySnapshot) {
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let request = String::from_utf8_lossy(&buf[..n]);
    let path = request
        .split_whitespace()
        .nth(1)
        .unwrap_or("/");

    let response = handle_route(path, snap);
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        response.status,
        response.body.len(),
    );
    let mut resp = header.into_bytes();
    resp.extend_from_slice(response.body.as_bytes());
    let _ = stream.write_all(&resp);
}

// ── Server ────────────────────────────────────────────────────────────────



pub(crate) trait TelemetryServerTelemetryImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_start(port: u16) -> std::io::Result<Self>;
    #[allow(dead_code, clippy::all)]
    fn imp_push_snapshot(&self, snap: TelemetrySnapshot);
    #[allow(dead_code, clippy::all)]
    fn imp_shutdown(&mut self);
}

impl TelemetryServerTelemetryImpl for TelemetryServer {
    /// Start the telemetry HTTP server on `port` in a background thread.
     fn imp_start(port: u16) -> std::io::Result<Self> {
        let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
        socket.set_reuse_address(true)?;
        let addr = socket2::SockAddr::from(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port));
        socket.bind(&addr)?;
        socket.listen(128)?;
        socket.set_nonblocking(false)?;

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&shutdown);
        let latest: Arc<Mutex<Option<TelemetrySnapshot>>> = Arc::new(Mutex::new(None));
        let latest_server = Arc::clone(&latest);

        let handle = thread::Builder::new()
            .name("scenedb-telemetry".into())
            .spawn(move || {
                loop {
                    if shutdown_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    match socket.accept() {
                        Ok((conn, _)) => {
                            let stream: TcpStream = conn.into();
                            let snap_guard = latest_server.lock().unwrap();
                            if let Some(ref snap) = *snap_guard {
                                handle_connection(stream, snap);
                            }
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            handle: Some(handle),
            shutdown,
            latest,
        })
    }

    /// Push a fresh snapshot for the server to serve.
    /// Call this from the main thread at frame boundaries or on demand.
     fn imp_push_snapshot(&self, snap: TelemetrySnapshot) {
        *self.latest.lock().unwrap() = Some(snap);
    }

    /// Signal the server thread to shut down and wait for it.
     fn imp_shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

}

pub(crate) const API_TELEMETRY_TELEMETRYSERVER: pulsar_scenedb::telemetry::TelemetryServerTelemetryFns = pulsar_scenedb::telemetry::TelemetryServerTelemetryFns {
    start: <TelemetryServer as TelemetryServerTelemetryImpl>::imp_start,
    push_snapshot: <TelemetryServer as TelemetryServerTelemetryImpl>::imp_push_snapshot,
    shutdown: <TelemetryServer as TelemetryServerTelemetryImpl>::imp_shutdown,
};




pub(crate) const API_TELEMETRY_FREE: pulsar_scenedb::telemetry::TelemetryFreeFns = pulsar_scenedb::telemetry::TelemetryFreeFns {
    log_query,
    collect_gpu_snapshot_metadata,
    collect_gpu_snapshot,
    collect_pool_snapshot,
};

fn query_log() -> &'static QueryLog {
    &QUERY_LOG
}

fn slow_query_log() -> &'static QueryLog {
    &SLOW_QUERY_LOG
}

pub(crate) const API_TELEMETRY_LOGS: pulsar_scenedb::telemetry::TelemetryLogFns =
    pulsar_scenedb::telemetry::TelemetryLogFns {
        query_log,
        slow_query_log,
    };
