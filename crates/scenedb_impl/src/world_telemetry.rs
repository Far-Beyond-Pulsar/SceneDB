//! World-level telemetry: a serializable snapshot of an archetype-based
//! [`crate::World`]'s live CPU-side state, for external inspector/debug
//! tooling.
//!
//! This complements, rather than replaces, [`crate::telemetry`]'s
//! `TelemetrySnapshot`: that type was built for the spatial-cell/GPU-store
//! layer (`CellStorage` + `SceneGpuStore`, fed by hand in
//! `examples/telemetry_demo.rs`), a separate storage layer from `World`'s
//! archetype-based ECS. `World` has no public API to enumerate its
//! archetypes/columns generically -- `ErasedColumn` is `pub(crate)`, by
//! design -- so this snapshot has to be built from inside the crate; that is
//! the entire reason this module exists as a small, deliberate addition here
//! rather than something downstream tooling can bolt on externally.
//!
//! Every column is always dumped as raw hex bytes per row via
//! `ErasedColumn`'s type-erased accessors -- a universal fallback that is
//! meaningful for the `#[gpu(layout = packed)]` POD components this crate's
//! GPU mirror requires, but **not** guaranteed meaningful for arbitrary
//! non-POD component types (a `String` field, for instance, dumps its `Vec`
//! internals, not its text).
//!
//! When a column's type is additionally registered with
//! `pulsar_reflection` (`#[derive(Reflectable)]`/`#[pulsar_type]` --
//! `pulsar_scenedb::token::TypeToken` already threads every `#[gpu]`
//! component type through that same registry, so this is the common case
//! for real engine components), each row is *also* decoded into a
//! structured `serde_json::Value` via `RUNTIME_TYPE_REGISTRY`, recursively
//! -- nested structs, enums, and wrapper types (`Vec`/`Option`/etc.) all
//! come through as real nested JSON, not just their top-level bytes. This
//! goes through `ErasedColumn::get_any`, which erases each row to `&dyn
//! Any` typed as the element type itself (unlike `as_any`, which erases to
//! the owning `Column<T>`), so the registry's `TypeId`-keyed dispatch finds
//! the right (monomorphized, macro-generated) serializer without this
//! module ever needing to know `T` at compile time.

#[allow(unused_imports)]
pub use pulsar_scenedb::world_telemetry::*;
#[allow(unused_imports)]
use crate::imps::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::component::{self, ComponentId, ErasedColumn};
use crate::world::World;
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;





















pub(crate) trait WorldWorldTelemetryImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_telemetry_snapshot(&self) -> WorldSnapshot;
    #[allow(dead_code, clippy::all)]
    fn imp_telemetry_snapshot_metadata(&self) -> WorldSnapshot;
    #[allow(dead_code, clippy::all)]
    fn imp_inspector_cpu_range(&self, request: &InspectorCpuRequest) -> Option<InspectorCpuResponse>;
}

impl WorldWorldTelemetryImpl for World {
    /// Collect a [`WorldSnapshot`] of this world's current archetypes.
    ///
    /// `O(total component bytes across all live entities)` -- copies every
    /// live column's raw bytes as hex. Intended for periodic polling by
    /// external inspector/debug tooling (e.g. once every few frames), not
    /// the hot render/simulation path.
     fn imp_telemetry_snapshot(&self) -> WorldSnapshot {
        profiling::profile_scope_loc!("World::telemetry_snapshot");
        let archetypes: Vec<ArchetypeSnapshot> = self
            .archetypes
            .iter()
            .map(|archetype| {
                let columns: Vec<ArchetypeColumnSnapshot> = archetype
                    .columns
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, col)| {
                        let col = col.as_ref()?;
                        let component_id = idx as u32;
                        let element_size = col.element_size();
                        let len = col.len();

                        // Reflection is opt-in per type (only types that
                        // registered via `#[derive(Reflectable)]`/
                        // `#[pulsar_type]` show up here), so check once
                        // rather than per row -- every row in a column
                        // shares the same element type -- and branch on it
                        // rather than always doing both encodings (see
                        // `rows_hex`'s doc comment for why that matters).
                        let is_reflectable = RUNTIME_TYPE_REGISTRY
                            .get_by_id(ErasedColumn::type_id(&**col))
                            .is_some();
                        let mut rows_hex = Vec::new();
                        let mut rows_reflected_vec = Vec::new();

                        if is_reflectable {
                            rows_reflected_vec.reserve(len);
                            for row in 0..len {
                                let value = match RUNTIME_TYPE_REGISTRY
                                    .serialize_json_for_any(col.get_any(row))
                                {
                                    Ok(v) => v,
                                    Err(e) => serde_json::json!({
                                        "__reflection_error__": e.to_string(),
                                    }),
                                };
                                rows_reflected_vec.push(value);
                            }
                        } else {
                            rows_hex.reserve(len);
                            for row in 0..len {
                                // SAFETY: `row < len == col.len()`.
                                let ptr = unsafe { col.get_raw(row) } as *const u8;
                                // SAFETY: `ptr` points at a live element of
                                // this column, valid for `element_size`
                                // bytes.
                                let bytes = unsafe { racy_bytes(ptr, element_size) };
                                rows_hex.push(hex_encode(&bytes));
                            }
                        }

                        let rows_reflected = is_reflectable.then_some(rows_reflected_vec);

                        Some(ArchetypeColumnSnapshot {
                            component_id,
                            type_name: component::type_name(ComponentId(component_id)),
                            element_size,
                            row_count: len,
                            rows_reflected,
                            rows_hex,
                        })
                    })
                    .collect();

                ArchetypeSnapshot {
                    id: archetype.id.0,
                    entity_count: archetype.entities.len(),
                    entities: archetype.entities.iter().map(|e| e.bits()).collect(),
                    columns,
                }
            })
            .collect();

        WorldSnapshot {
            entity_count: archetypes.iter().map(|a| a.entity_count).sum(),
            gpu: self.gpu_mirror().map(|mirror| {
                let texture_store = mirror.imp_texture_store();
                let texture_store = texture_store.as_ref().and_then(|store| store.read().ok());
                crate::telemetry::collect_gpu_snapshot(mirror.store(), texture_store.as_deref())
            }),
            extensions: std::collections::BTreeMap::new(),
            archetypes,
        }
    }

    /// Metadata-only counterpart to [Self::telemetry_snapshot]. It walks
    /// archetype/column headers but never visits an ECS row, calls reflection,
    /// or performs GPU readback.
     fn imp_telemetry_snapshot_metadata(&self) -> WorldSnapshot {
        let archetypes = self.archetypes.iter().map(|archetype| ArchetypeSnapshot {
            id: archetype.id.0,
            entity_count: archetype.entities.len(),
            entities: Vec::new(),
            columns: archetype.columns.iter().enumerate().filter_map(|(idx, col)| {
                let col = col.as_ref()?;
                Some(ArchetypeColumnSnapshot {
                    component_id: idx as u32,
                    type_name: component::type_name(ComponentId(idx as u32)),
                    element_size: col.element_size(),
                    row_count: col.len(),
                    rows_reflected: None,
                    rows_hex: Vec::new(),
                })
            }).collect(),
        }).collect::<Vec<_>>();
        WorldSnapshot {
            entity_count: archetypes.iter().map(|a| a.entity_count).sum(),
            gpu: self.gpu_mirror().map(|mirror| {
                let texture_store = mirror.imp_texture_store();
                let texture_store = texture_store.as_ref().and_then(|store| store.read().ok());
                crate::telemetry::collect_gpu_snapshot_metadata(mirror.store(), texture_store.as_deref())
            }),
            extensions: std::collections::BTreeMap::new(),
            archetypes,
        }
    }

    /// Capture one CPU column window. The requested bounds are clamped before
    /// any row access, so this method is genuinely range-limited rather than
    /// a full snapshot followed by pruning.
     fn imp_inspector_cpu_range(&self, request: &InspectorCpuRequest) -> Option<InspectorCpuResponse> {
        profiling::profile_scope_loc!("World::telemetry::inspector_cpu_range");
        let archetype = self.archetypes.get(request.archetype_id as usize)?;
        let col = archetype.columns.get(request.component_id as usize)?.as_ref()?;
        let start = request.row_start.min(col.len());
        let end = start.saturating_add(request.row_count).min(col.len());
        let reflected = RUNTIME_TYPE_REGISTRY.get_by_id(ErasedColumn::type_id(&**col)).is_some();
        let mut entities = Vec::with_capacity(end.saturating_sub(start));
        let mut rows_hex = Vec::new();
        let mut rows_reflected = reflected.then(Vec::new);
        for row in start..end {
            entities.push(archetype.entities[row].bits());
            if let Some(values) = rows_reflected.as_mut() {
                values.push(RUNTIME_TYPE_REGISTRY.serialize_json_for_any(col.get_any(row)).unwrap_or_else(|error| serde_json::json!({"__reflection_error__": error.to_string()})));
            } else {
                // SAFETY: `row` is below `end`, at most `col.len()`.
                let ptr = unsafe { col.get_raw(row) } as *const u8;
                // SAFETY: as above.
                let bytes = unsafe { racy_bytes(ptr, col.element_size()) };
                rows_hex.push(hex_encode(&bytes));
            }
        }
        Some(InspectorCpuResponse { archetype_id: request.archetype_id, component_id: request.component_id, row_start: start, entities, rows_hex, rows_reflected })
    }

}

pub(crate) const API_WORLD_TELEMETRY_WORLD: pulsar_scenedb::world_telemetry::WorldWorldTelemetryFns = pulsar_scenedb::world_telemetry::WorldWorldTelemetryFns {
    telemetry_snapshot: <World as WorldWorldTelemetryImpl>::imp_telemetry_snapshot,
    telemetry_snapshot_metadata: <World as WorldWorldTelemetryImpl>::imp_telemetry_snapshot_metadata,
    inspector_cpu_range: <World as WorldWorldTelemetryImpl>::imp_inspector_cpu_range,
};


fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(hex_char(b >> 4));
        s.push(hex_char(b & 0x0f));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy)]
    struct Pos(i32, i32);
    #[derive(Clone, Copy)]
    struct Vel(i32, i32);

    /// A request's `cpu_ranges` must be serviced together and returned in
    /// order in a single response -- this is the property the 4-pane
    /// inspector relies on, since the shared-memory bridge only delivers the
    /// latest request and cannot carry two separate requests in flight.
    #[test]
    fn multi_range_request_returns_every_window_in_one_ordered_response() {
        let mut world = World::new();
        world.spawn_bundle((Pos(10, 11), Vel(20, 21)));
        world.spawn_bundle((Pos(30, 31), Vel(40, 41)));

        let meta = world.telemetry_snapshot_metadata();
        let arch = meta
            .archetypes
            .iter()
            .find(|a| !a.columns.is_empty())
            .expect("spawned archetype");
        let pos = arch
            .columns
            .iter()
            .find(|c| c.type_name.ends_with("Pos"))
            .expect("Pos column");
        let vel = arch
            .columns
            .iter()
            .find(|c| c.type_name.ends_with("Vel"))
            .expect("Vel column");

        let queue = Arc::new(Mutex::new(VecDeque::<Vec<u8>>::new()));
        let responses = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        world.set_inspector_request_queue(queue.clone());
        {
            let responses = responses.clone();
            world.set_inspector_response_callback(Arc::new(move |bytes| {
                responses.lock().unwrap().push(bytes);
            }));
        }

        let request = serde_json::json!({
            "request_id": 7,
            "cpu": null,
            "cpu_ranges": [
                {
                    "archetype_id": arch.id,
                    "component_id": pos.component_id,
                    "row_start": 0,
                    "row_count": 2,
                },
                {
                    "archetype_id": arch.id,
                    "component_id": vel.component_id,
                    "row_start": 1,
                    "row_count": 1,
                },
            ],
            "gpu": null,
        });
        queue
            .lock()
            .unwrap()
            .push_back(serde_json::to_vec(&request).unwrap());

        world.publish_inspector_snapshot();

        let responses = responses.lock().unwrap();
        assert_eq!(responses.len(), 1, "one request must yield one response");
        let value: serde_json::Value = serde_json::from_slice(&responses[0]).unwrap();
        assert_eq!(value["request_id"].as_u64(), Some(7));

        let ranges = value["cpu_ranges"].as_array().expect("cpu_ranges present");
        assert_eq!(ranges.len(), 2, "one entry per requested range, in order");

        assert_eq!(ranges[0]["component_id"].as_u64(), Some(pos.component_id as u64));
        assert_eq!(ranges[0]["row_start"].as_u64(), Some(0));
        assert_eq!(ranges[0]["entities"].as_array().unwrap().len(), 2);
        // A plain (non-`Reflectable`) component dumps raw hex, not JSON.
        assert_eq!(ranges[0]["rows_hex"].as_array().unwrap().len(), 2);
        assert!(ranges[0]["rows_reflected"].is_null());

        assert_eq!(ranges[1]["component_id"].as_u64(), Some(vel.component_id as u64));
        assert_eq!(ranges[1]["row_start"].as_u64(), Some(1));
        assert_eq!(ranges[1]["entities"].as_array().unwrap().len(), 1);

        // Same archetype row => same entity bits across every column.
        assert_eq!(
            ranges[0]["entities"][1], ranges[1]["entities"][0],
            "row 1 must address the same entity in both columns"
        );
    }
}

/// A column element's bytes, copied with atomic loads: a shared writer may be
/// storing to a `SharedCell` while this runs under `&World` (the result may be
/// torn across words, which a debug view tolerates). Word-shaped elements are
/// read as `u32`s, the width shared writers store them with.
///
/// # Safety
/// `ptr` points at `len` live bytes.
unsafe fn racy_bytes(ptr: *const u8, len: usize) -> Vec<u8> {
    use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
    let mut out = Vec::with_capacity(len);
    // SAFETY: in bounds and aligned (checked for the word path).
    unsafe {
        if len % 4 == 0 && ptr as usize % 4 == 0 {
            for i in 0..len / 4 {
                let word = AtomicU32::from_ptr((ptr as *mut u32).add(i)).load(Ordering::Relaxed);
                out.extend_from_slice(&word.to_ne_bytes());
            }
        } else {
            for i in 0..len {
                out.push(AtomicU8::from_ptr((ptr as *mut u8).add(i)).load(Ordering::Relaxed));
            }
        }
    }
    out
}
