//! A derived-data cache on disk: the Disk tier of an asset.
//!
//! An asset's loader turns a source file (a JPEG, a model) into the form the
//! engine wants (mips, compressed blocks, parsed geometry). That conversion
//! can be expensive and its result depends only on the source and some
//! settings, so it is done once and kept: [`derive_cached`] returns the cached result
//! when the source and settings are unchanged, and runs the kind's `build`
//! function and stores what it returns when they are not.
//!
//! Together with [`crate::Residency`] this gives the asset layer its tiers.
//! The source file is the cold copy, the derived file is the warm one, the
//! residency cache is RAM, and a texture store is VRAM. A value dropped from
//! RAM is rebuilt by reading the derived file, which costs a read, where
//! rebuilding from the source costs a decode and an encode.
//!
//! The cache knows nothing about what it stores. The payload is opaque bytes;
//! the kind owns the format and bumps `version` when it changes.
//!
//! # Keys
//!
//! A key is a 128-bit FNV-1a hash of the kind, the source path, the source's
//! length and modification time, the settings string and the format version.
//! It does not read the source's contents: a file whose length and mtime are
//! unchanged is assumed unchanged. That is the usual build-system trade, and
//! it makes a cache hit cost one `stat` and one read.
//!
//! # Files
//!
//! `<dir>/<kind>/<key as 32 hex digits>.pdd`, a 32-byte header (magic, format
//! version, payload length, key) followed by the payload. Files are written to
//! a temporary name and renamed into place, so a reader sees a whole file or
//! none. A file whose header does not match is treated as a miss and replaced.
//! The payload is not checksummed; truncation is caught by the length check.

#[allow(unused_imports)]
pub use pulsar_scenedb::derived::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use pulsar_scenedb::{MappedFile, SharedSlice};

const MAGIC: [u8; 4] = *b"PDD1";
const HEADER_LEN: usize = 32;
const EXTENSION: &str = "pdd";



fn state() -> std::sync::MutexGuard<'static, State> {
    crate::assets::registries()
        .derived
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

/// Where derived files go; `None` (the default) turns the cache off and makes
/// [`derive_cached`] always run `build`.
pub fn set_derived_cache_dir(dir: Option<PathBuf>) {
    let mut state = state();
    state.dir = dir;
    state.on_disk = None;
}

pub fn derived_cache_dir() -> Option<PathBuf> {
    state().dir.clone()
}



pub fn derived_stats() -> DerivedStats {
    let state = state();
    DerivedStats {
        hits: state.hits,
        misses: state.misses,
        bytes_read: state.bytes_read,
        bytes_written: state.bytes_written,
        errors: state.errors,
    }
}



fn source_stamp(source: &Path) -> Result<(u64, u128), String> {
    let meta = std::fs::metadata(source)
        .map_err(|error| format!("could not stat '{}': {error}", source.display()))?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos());
    Ok((meta.len(), modified))
}

/// The key of `request` for a source with the given length and mtime.
pub(crate) fn key_of(request: &DerivedRequest, length: u64, modified: u128) -> u128 {
    let mut hash: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    let prime: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    let mut feed = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u128::from(byte);
            hash = hash.wrapping_mul(prime);
        }
    };
    feed(request.kind.as_bytes());
    feed(&[0]);
    feed(request.source.to_string_lossy().as_bytes());
    feed(&[0]);
    feed(&length.to_le_bytes());
    feed(&modified.to_le_bytes());
    feed(request.settings.as_bytes());
    feed(&[0]);
    feed(&request.version.to_le_bytes());
    hash
}

fn file_of(dir: &Path, kind: &str, key: u128) -> PathBuf {
    dir.join(kind).join(format!("{key:032x}.{EXTENSION}"))
}

fn read_cached(path: &Path, key: u128, version: u32) -> Option<Vec<u8>> {
    use std::io::Read;
    let (mut file, length) = open_cached(path, key, version)?;
    let mut payload = Vec::with_capacity(usize::try_from(length).ok()?);
    file.read_to_end(&mut payload).ok()?;
    (payload.len() as u64 == length).then_some(payload)
}

/// The payload of the cache file at `path` where it lies, mapped: `None` when
/// it is not a whole cache file for `key` and `version`, or cannot be mapped.
fn map_cached(path: &Path, key: u128, version: u32) -> Option<SharedSlice<u8>> {
    let (file, _) = open_cached(path, key, version)?;
    let map = MappedFile::map(&file)?;
    map.bytes(HEADER_LEN..map.len())
}

/// Opens the cache file at `path` at its payload, whose length it returns:
/// `None` when it is not a whole cache file for `key` and `version`.
fn open_cached(path: &Path, key: u128, version: u32) -> Option<(std::fs::File, u64)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let file_length = file.metadata().ok()?.len();
    let mut header = [0u8; HEADER_LEN];
    file.read_exact(&mut header).ok()?;
    if header[..4] != MAGIC {
        return None;
    }
    let stored_version = u32::from_le_bytes(header[4..8].try_into().ok()?);
    let length = u64::from_le_bytes(header[8..16].try_into().ok()?);
    let stored_key = u64::from_le_bytes(header[16..24].try_into().ok()?);
    let whole = file_length.checked_sub(HEADER_LEN as u64) == Some(length);
    (stored_version == version && stored_key == key as u64 && whole).then_some((file, length))
}

/// Byte ranges `(offset, length)` of the payload of the cache file at `path`, read without
/// reading the rest: `None` when the file is not a whole cache file for `key` and `version`, or a
/// range lies past the payload. The header is checked as [`read_cached`] checks it.
fn read_cached_ranges(path: &Path, key: u128, version: u32, ranges: &[(u64, usize)]) -> Option<Vec<Vec<u8>>> {
    use std::io::{Read, Seek, SeekFrom};
    let (mut file, length) = open_cached(path, key, version)?;
    let mut out = Vec::with_capacity(ranges.len());
    for &(offset, count) in ranges {
        if offset.checked_add(count as u64)? > length {
            return None;
        }
        file.seek(SeekFrom::Start(HEADER_LEN as u64 + offset)).ok()?;
        let mut bytes = vec![0u8; count];
        file.read_exact(&mut bytes).ok()?;
        out.push(bytes);
    }
    Some(out)
}

/// What the cache leaves free on its disk, for the system and the person's own
/// files.
const KEEP_FREE: u64 = 2 << 30;

/// Whether `free` bytes (`None`: unknown) hold `size` more and leave
/// [`KEEP_FREE`].
fn leaves_space(free: Option<u64>, size: u64) -> bool {
    free.is_none_or(|free| free.saturating_sub(size) >= KEEP_FREE)
}

fn write_cached(
    path: &Path,
    key: u128,
    version: u32,
    payload: &[u8],
    unique: u64,
) -> std::io::Result<()> {
    let dir = path.parent().expect("cache files have a folder");
    std::fs::create_dir_all(dir)?;
    let size = payload.len() as u64;
    if !leaves_space(pulsar_scenedb::shared_slice::free_space(dir), size) {
        let mut state = state();
        if !std::mem::replace(&mut state.told_short_of_space, true) {
            tracing::warn!(
                "the disk of '{}' is nearly full: derived data ({} MiB here) is made again at \
                 every start and held in memory instead of cached",
                dir.display(),
                size >> 20
            );
        }
        return Err(std::io::ErrorKind::StorageFull.into());
    }
    let mut bytes = Vec::with_capacity(HEADER_LEN);
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&version.to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(key as u64).to_le_bytes());
    bytes.extend_from_slice(&[0; 8]);
    let temp = dir.join(format!(
        ".{:032x}.{}.{}.tmp",
        key,
        std::process::id(),
        unique
    ));
    // Header and payload as they are: no second copy of the payload.
    let write = || {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(&bytes)?;
        file.write_all(payload)
    };
    write().and_then(|()| std::fs::rename(&temp, path)).inspect_err(|_| {
        let _ = std::fs::remove_file(&temp);
    })
}





/// Whether the file at `path` is what a write that never finished left (the
/// process ended in the middle of it). A write takes seconds; an hour leaves room
/// for one of another process.
fn is_left_behind(path: &Path, modified: Option<SystemTime>) -> bool {
    const OLD: std::time::Duration = std::time::Duration::from_secs(3600);
    path.extension().is_some_and(|ext| ext == "tmp")
        && modified
            .and_then(|at| at.elapsed().ok())
            .is_some_and(|age| age > OLD)
}

/// Delete the least recently used derived files until the cache is at most
/// `max_bytes`. Recency is the file's modification time, which [`derive_cached`]
/// refreshes on every hit.
pub fn prune_derived_cache(max_bytes: u64) -> std::io::Result<PruneReport> {
    let Some(dir) = derived_cache_dir() else {
        return Ok(PruneReport::default());
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for kind in std::fs::read_dir(&dir)?.flatten() {
        if !kind.path().is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(kind.path())?.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == EXTENSION) {
                if let Ok(meta) = entry.metadata() {
                    files.push((meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), meta.len(), path));
                }
            } else if is_left_behind(&path, entry.metadata().and_then(|meta| meta.modified()).ok()) {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    files.sort_by_key(|(modified, _, _)| *modified);
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    let mut report = PruneReport::default();
    for (_, len, path) in &files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            total -= len;
            report.removed_files += 1;
            report.removed_bytes += len;
        }
    }
    report.kept_bytes = total;
    state().on_disk = Some(total);
    Ok(report)
}

/// `bytes` were written to the cache: prunes it past its limit.
pub fn wrote(bytes: u64) {
    let target = {
        let mut state = state();
        state.on_disk = state.on_disk.map(|total| total + bytes);
        let Some(limit) = state.limit else {
            return;
        };
        let within = state
            .on_disk
            .is_some_and(|total| total <= state.prune_past.max(limit));
        if within || state.pruning {
            return;
        }
        state.pruning = true;
        limit - limit / 16
    };
    let pruned = prune_derived_cache(target);
    let mut state = state();
    state.pruning = false;
    if let (Ok(report), Some(limit)) = (pruned, state.limit) {
        // Files in use may not go: then look again only after another
        // sixteenth, not at every write.
        state.prune_past = report.kept_bytes + limit / 16;
        if report.removed_files > 0 {
            tracing::info!(
                "derived-data cache pruned while in use: removed {} files ({} MiB), {} MiB kept",
                report.removed_files,
                report.removed_bytes >> 20,
                report.kept_bytes >> 20
            );
        }
    }
}

/// Delete the cached result for `request`, if there is one. For a caller that
/// finds a payload it cannot use (a format the cache's own checks cannot
/// judge): the next [`derive_cached`] builds a fresh one.
pub fn forget_derived(request: &DerivedRequest) {
    let Some(dir) = derived_cache_dir() else {
        return;
    };
    if let Ok((length, modified)) = source_stamp(request.source) {
        let key = key_of(request, length, modified);
        let _ = std::fs::remove_file(file_of(&dir, request.kind, key));
    }
}

pub(crate) const API_DERIVED_FREE: pulsar_scenedb::derived::DerivedFreeFns = pulsar_scenedb::derived::DerivedFreeFns {
    state,
    set_derived_cache_dir,
    derived_cache_dir,
    derived_stats,
    source_stamp,
    key_of,
    file_of,
    read_cached,
    map_cached,
    read_cached_ranges,
    write_cached,
    prune_derived_cache,
    wrote,
    forget_derived,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_old_unfinished_write_is_left_behind() {
        let old = SystemTime::now().checked_sub(std::time::Duration::from_secs(7200));
        assert!(is_left_behind(Path::new(".0a.12.3.tmp"), old));
        assert!(!is_left_behind(Path::new(".0a.12.3.tmp"), Some(SystemTime::now())));
        assert!(!is_left_behind(Path::new("0a.pdd"), old));
        assert!(!is_left_behind(Path::new(".0a.12.3.tmp"), None));
    }

    #[test]
    #[cfg_attr(miri, ignore = "asks the file system for its free space")]
    fn the_cache_leaves_space_on_its_disk() {
        assert!(leaves_space(None, u64::MAX), "unknown: write as before");
        assert!(leaves_space(Some(KEEP_FREE + 10), 10));
        assert!(!leaves_space(Some(KEEP_FREE + 10), 11));
        assert!(!leaves_space(Some(5), 10));
        let here = pulsar_scenedb::shared_slice::free_space(&std::env::temp_dir());
        assert!(here.is_none_or(|free| free > 0));
        if cfg!(any(windows, target_os = "linux", target_os = "macos")) {
            assert!(here.is_some(), "known on a desktop");
        }
    }
}
