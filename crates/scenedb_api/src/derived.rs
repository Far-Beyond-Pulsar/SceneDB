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

#![allow(unused_imports)]
use std::path::Path;
use std::path::PathBuf;
use std::time::SystemTime;

use crate::shared_slice::SharedSlice;

/// Process-wide cache settings and counters, reached through the asset
/// registries so every statically linked copy of this crate shares them.
#[derive(Default)]
#[doc(hidden)] pub struct State {
    #[doc(hidden)] pub dir: Option<PathBuf>,
    #[doc(hidden)] pub hits: u64,
    #[doc(hidden)] pub misses: u64,
    #[doc(hidden)] pub bytes_read: u64,
    #[doc(hidden)] pub bytes_written: u64,
    #[doc(hidden)] pub errors: u64,
    /// Makes temporary file names unique within the process.
    #[doc(hidden)] pub temp: u64,
    /// The most the files may take ([`set_derived_cache_limit`]).
    #[doc(hidden)] pub limit: Option<u64>,
    /// What the files took when last counted and what was written since;
    /// `None` until they are counted.
    #[doc(hidden)] pub on_disk: Option<u64>,
    /// Prune when `on_disk` passes this.
    #[doc(hidden)] pub prune_past: u64,
    /// A thread is pruning.
    #[doc(hidden)] pub pruning: bool,
    /// The disk ran short once, and it was said.
    #[doc(hidden)] pub told_short_of_space: bool,
}

/// Counters since the process started, for diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DerivedStats {
    /// Requests answered from a file.
    pub hits: u64,
    /// Requests that ran `build`.
    pub misses: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Cache files that could not be read or written (the request still
    /// succeeded by building).
    pub errors: u64,
}

/// Keeps the cache within `bytes` while it is written to: the write that takes
/// it past them deletes the least recently used files, on the thread that
/// wrote, down to a sixteenth below. `None` (the default) prunes only in
/// [`prune_derived_cache`].
pub fn set_derived_cache_limit(bytes: Option<u64>) {
    let mut state = state();
    state.limit = bytes;
    state.on_disk = None;
}

/// What to derive: the kind, the source, and everything else the result
/// depends on.
#[derive(Clone, Copy, Debug)]
pub struct DerivedRequest<'a> {
    /// The asset kind; also the folder the file goes in.
    pub kind: &'a str,
    pub source: &'a Path,
    /// Every setting the result depends on, as a string (a size cap, a target
    /// format). A change makes a new key.
    pub settings: &'a str,
    /// The kind's format version: bump it when `build` changes what it returns.
    pub version: u32,
}

/// The derived form of `request.source`: read from the cache when the source
/// and settings are unchanged, otherwise built by `build` and stored. With no
/// cache directory set this is just `build()`. A cache file that cannot be
/// read or written never fails the request; it is counted in
/// [`DerivedStats::errors`] and `build` runs.
pub fn derive_cached(
    request: &DerivedRequest,
    build: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    derive_with(request, build, read_cached, |payload, _| payload)
}

/// [`derive_cached`], with the payload left in its cache file and mapped
/// rather than read into memory: only what is read of it is loaded, and it
/// takes no memory of the process ([`crate::shared_slice`]). It starts at an offset
/// aligned to 32 bytes. On the heap where files are not mapped, or when no
/// cache directory is set.
pub fn derive_mapped(
    request: &DerivedRequest,
    build: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<SharedSlice<u8>, String> {
    derive_with(
        request,
        build,
        |path, key, version| {
            map_cached(path, key, version)
                .or_else(|| read_cached(path, key, version).map(SharedSlice::from))
        },
        |payload, written| {
            written
                .and_then(|(path, key)| map_cached(path, key, request.version))
                .unwrap_or_else(|| payload.into())
        },
    )
}

/// The cached payload as `read` takes it from its file, or the built one as
/// `keep` holds it, given the file it was written to (`None` when it was not).
fn derive_with<P: std::ops::Deref<Target = [u8]>>(
    request: &DerivedRequest,
    build: impl FnOnce() -> Result<Vec<u8>, String>,
    read: impl FnOnce(&Path, u128, u32) -> Option<P>,
    keep: impl FnOnce(Vec<u8>, Option<(&Path, u128)>) -> P,
) -> Result<P, String> {
    let Some(dir) = derived_cache_dir() else {
        return Ok(keep(build()?, None));
    };
    let (length, modified) = source_stamp(request.source)?;
    let key = key_of(request, length, modified);
    let path = file_of(&dir, request.kind, key);

    if let Some(payload) = read(&path, key, request.version) {
        // Recently used files are the last to be pruned.
        if let Ok(file) = std::fs::OpenOptions::new().write(true).open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        let mut state = state();
        state.hits += 1;
        state.bytes_read += payload.len() as u64;
        return Ok(payload);
    }

    let payload = build()?;
    let unique = {
        let mut state = state();
        state.temp += 1;
        state.temp
    };
    let written = write_cached(&path, key, request.version, &payload, unique);
    {
        let mut state = state();
        state.misses += 1;
        match &written {
            Ok(()) => state.bytes_written += payload.len() as u64,
            Err(_) => state.errors += 1,
        }
    }
    if written.is_ok() {
        wrote(payload.len() as u64);
    }
    Ok(keep(payload, written.is_ok().then_some((path.as_path(), key))))
}

/// Byte ranges `(offset, length)` of the derived payload of `request`, read from its cache file
/// without reading the rest of the file: how a consumer that needs a part of a large derived
/// form (a tile of a cooked texture) does not load the whole. `None` when no cache is set, the
/// file is not there or does not match the source and settings ([`derive_cached`] makes it), or a
/// range lies past the payload.
pub fn derived_ranges(request: &DerivedRequest, ranges: &[(u64, usize)]) -> Option<Vec<Vec<u8>>> {
    let dir = derived_cache_dir()?;
    let (length, modified) = source_stamp(request.source).ok()?;
    let key = key_of(request, length, modified);
    let path = file_of(&dir, request.kind, key);
    let bytes = read_cached_ranges(&path, key, request.version, ranges)?;
    let mut state = state();
    state.bytes_read += bytes.iter().map(|part| part.len() as u64).sum::<u64>();
    Some(bytes)
}

/// What [`prune_derived_cache`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PruneReport {
    pub removed_files: usize,
    pub removed_bytes: u64,
    pub kept_bytes: u64,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct DerivedFreeFns via (crate::boundary::api().derived_free);
    free {
        #[doc(hidden)]
        pub fn state() -> std::sync::MutexGuard<'static, State>;
        /// Where derived files go; `None` (the default) turns the cache off and makes
        /// [`derive_cached`] always run `build`.
        pub fn set_derived_cache_dir(dir: Option<PathBuf>);
        pub fn derived_cache_dir() -> Option<PathBuf>;
        pub fn derived_stats() -> DerivedStats;
        #[doc(hidden)]
        pub fn source_stamp(source: &Path) -> Result<(u64, u128), String>;
        /// The key of `request` for a source with the given length and mtime.
        #[doc(hidden)]
        pub fn key_of(request: &DerivedRequest, length: u64, modified: u128) -> u128;
        #[doc(hidden)]
        pub fn file_of(dir: &Path, kind: &str, key: u128) -> PathBuf;
        #[doc(hidden)]
        pub fn read_cached(path: &Path, key: u128, version: u32) -> Option<Vec<u8>>;
        #[doc(hidden)]
        pub fn map_cached(path: &Path, key: u128, version: u32) -> Option<SharedSlice<u8>>;
        /// Ranges `(offset, length)` of a cache file's payload, read without the rest of it
        /// ([`derived_ranges`] is the call for a request).
        #[doc(hidden)]
        pub fn read_cached_ranges(path: &Path, key: u128, version: u32, ranges: &[(u64, usize)]) -> Option<Vec<Vec<u8>>>;
        #[doc(hidden)]
        pub fn write_cached(path: &Path, key: u128, version: u32, payload: &[u8], unique: u64) -> std::io::Result<()>;
        /// Delete the least recently used derived files until the cache is at most
        /// `max_bytes`. Recency is the file's modification time, which [`derive_cached`]
        /// refreshes on every hit.
        pub fn prune_derived_cache(max_bytes: u64) -> std::io::Result<PruneReport>;
        /// `bytes` were written to the cache: prunes it past its limit.
        #[doc(hidden)]
        pub fn wrote(bytes: u64);
        /// Delete the cached result for `request`, if there is one. For a caller that
        /// finds a payload it cannot use (a format the cache's own checks cannot
        /// judge): the next [`derive_cached`] builds a fresh one.
        pub fn forget_derived(request: &DerivedRequest);
    }
}
