//! Every piece of process-wide state in this crate is listed, with why a
//! plugin's static copy may keep its own (Pulsar-Native#1083). State a
//! plugin's copy must share with the editor's (component ids, counters,
//! registration tables) goes through `crate::runtime`; anything else would
//! silently //! split between the editor and its plugins.
//!
//! The state belongs to the implementation (`scenedb_impl`). The API (this
//! crate) may hold only the `inventory::collect!` declarations, which a
//! plugin's `submit!` must reach. (The table pointer `pulsar_boundary::load!`
//! generates is the loader itself, and is not written in these sources.)

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The API's only declarations: the registration lists plugins submit to.
const API_LISTED: &[(&str, usize, &str)] = &[
    ("component_methods.rs", 1, "collect!(WorldMethodRegistration)"),
    ("gpu/world_mirror.rs", 3, "collect! of the three GPU registrations"),
    ("handle_ledger.rs", 1, "collect!(HandleLedgerRegistration)"),
];

/// `(file under scenedb_impl/src/, declarations, why)`.
const LISTED: &[(&str, usize, &str)] = &[
    (
        "assets.rs",
        1,
        "the loader threads' job queue: each copy runs the loads its own calls start, with the \
         loaders and payloads shared through the runtime",
    ),
    (
        "component.rs",
        1,
        "KNOWN_IDS: per-copy TypeId -> ComponentId table, filled from the runtime and read by the API",
    ),
    (
        "component_methods.rs",
        3,
        "the world method inventory list and the method table, extended through the runtime",
    ),
    (
        "gpu/mod.rs",
        1,
        "the test device shared by one copy's GPU unit tests",
    ),
    (
        "gpu/shared_textures.rs",
        1,
        "NEXT_TICKET: tells one in-flight texture upload from a later one for the same slot; made and compared by the one implementation",
    ),
    (
        "gpu/tier_layout.rs",
        1,
        "per-copy segment layouts by TypeId, derived from the type alone",
    ),
    (
        "gpu/vram.rs",
        2,
        "the owner-scope hook and the list of VRAM users: one implementation copy per process holds them, read by the engine's memory views",
    ),
    (
        "gpu/world_mirror.rs",
        3,
        "the GPU mirror inventory lists and their tables, extended through the runtime",
    ),
    (
        "handle.rs",
        1,
        "Handle's RuntimeTypeInfo, immutable once built",
    ),
    (
        "handle_ledger.rs",
        3,
        "the handle ledger inventory list and its table, extended through the runtime; a \
         per-thread scratch buffer",
    ),
    (
        "load_gate.rs",
        2,
        "the budget of loads in flight and the count of those waiting: it gates this copy's own \
         loader queue (assets.rs)",
    ),
    (
        "par_pool.rs",
        1,
        "the parked worker threads of World::par_for_each; one pool per implementation copy",
    ),
    (
        "runtime.rs",
        8,
        "the runtime itself: OWN, ATTACHED, and the state it owns; and one test's other-ABI runtime",
    ),
    (
        "lib.rs",
        2,
        "test builds only: the constructor that installs the test binary's own table, and Miri's \
         once-only link of the profiler",
    ),
    ("simd.rs", 1, "a constant lookup table"),
    (
        "table.rs",
        1,
        "the function table this library hands the API: immutable",
    ),
    (
        "telemetry.rs",
        2,
        "per-copy query logs; each copy reports its own queries",
    ),
];

fn is_state(line: &str) -> bool {
    let line = line.trim_start();
    if line.starts_with("//") {
        return false;
    }
    if ["thread_local!", "inventory::collect!", "lazy_static!"]
        .iter()
        .any(|needle| line.contains(needle))
    {
        return true;
    }
    let mut rest = line;
    if let Some(after) = rest.strip_prefix("pub") {
        rest = match after.strip_prefix('(') {
            Some(scoped) => scoped.split_once(')').map_or("", |(_, r)| r),
            None => after,
        }
        .trim_start();
    }
    let Some(rest) = rest.strip_prefix("static ") else {
        return false;
    };
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("mut ").unwrap_or(rest);
    rest.starts_with(|c: char| c.is_ascii_uppercase() || c == '_')
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn found() -> BTreeMap<String, usize> {
    found_in("../scenedb_impl/src")
}

fn found_in(dir: &str) -> BTreeMap<String, usize> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    let mut files = Vec::new();
    walk(&src, &mut files);
    let mut out = BTreeMap::new();
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        let count = text.lines().filter(|line| is_state(line)).count();
        if count > 0 {
            let rel = file.strip_prefix(&src).unwrap();
            out.insert(rel.to_string_lossy().replace('\\', "/"), count);
        }
    }
    out
}

fn problems(found: &BTreeMap<String, usize>) -> Vec<String> {
    problems_against(found, LISTED)
}

fn problems_against(found: &BTreeMap<String, usize>, list: &[(&str, usize, &str)]) -> Vec<String> {
    let mut problems = Vec::new();
    for (file, count) in found {
        match list.iter().find(|(f, _, _)| f == file) {
            Some((_, listed, _)) if listed == count => {}
            Some((_, listed, _)) => problems.push(format!(
                "src/{file}: {count} process-wide state declaration(s), {listed} listed"
            )),
            None => problems.push(format!(
                "src/{file}: {count} unlisted process-wide state declaration(s)"
            )),
        }
    }
    for (file, _, _) in list {
        if !found.contains_key(*file) {
            problems.push(format!("src/{file}: listed state is gone; remove it"));
        }
    }
    problems
}

#[test]
fn process_wide_state_goes_through_the_runtime() {
    let problems = problems(&found());
    assert!(
        problems.is_empty(),
        "state a plugin's copy must share goes through crate::runtime \
         (Pulsar-Native#1083); list a per-copy exception with its reason:\n{}",
        problems.join("\n")
    );
}

#[test]
fn the_api_holds_no_state_beyond_the_registration_lists() {
    let problems = problems_against(&found_in("src"), API_LISTED);
    assert!(
        problems.is_empty(),
        "scenedb_api must hold no state: it belongs in scenedb_impl:
{}",
        problems.join("
")
    );
}

#[test]
fn unlisted_state_is_reported() {
    assert!(is_state("static NEXT: AtomicU64 = AtomicU64::new(1);"));
    assert!(is_state(
        "    pub(crate) static mut TABLE: [u8; 4] = [0; 4];"
    ));
    assert!(is_state("thread_local! {"));
    assert!(!is_state("fn f() -> &'static str {"));
    assert!(!is_state("// static NOTE: u8 = 0;"));

    let mut found = found();
    *found.entry("component.rs".to_string()).or_default() += 1;
    found.insert("new_state.rs".to_string(), 1);
    assert_eq!(problems(&found).len(), 2);
}
