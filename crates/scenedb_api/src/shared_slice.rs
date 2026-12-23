//! [`SharedSlice`]: elements held once and shared, on the heap or as a range
//! of a mapped file.
//!
//! An asset's payload is read by the frame that uploads it and by tools now
//! and then. On the heap it takes process memory for as long as anything shows
//! the asset. A payload whose file stores it in the layout the engine reads can
//! be mapped instead: its readers see the same `&[T]`, the operating system
//! reads a page when it is first touched, and a page nobody touched, or one it
//! took back, costs no memory. Mapped pages do not count towards the memory the
//! system has promised (Windows' commit charge), since the file backs them.
//!
//! # Where pages are read
//!
//! Touching a page that is not in memory waits for the disk. A thread that
//! must not wait (the frame, the UI) reads a mapped slice only after a worker
//! has: [`SharedSlice::touch`], or the same read done there first.
//!
//! # Files under a mapping
//!
//! A mapped file must never be written in place. Every writer of such a file
//! writes a new one and renames it over the old name; the mapping keeps
//! reading the old file until it is dropped.
//! [`MappedFile::map`] maps only where the system holds to that.

use std::ops::{Deref, Range};
use std::sync::Arc;

use crate::page::Pod;

/// A file mapped for reading. Clones share one mapping.
#[derive(Clone)]
pub struct MappedFile(Arc<memmap2::Mmap>);

impl MappedFile {
    /// Maps the whole of `file`, or `None` where that cannot be done safely
    /// (the caller reads it instead).
    ///
    /// Only a file on a disk of this machine: the pages of a file on a network
    /// share can stop being readable. Windows also refuses to shorten a mapped
    /// file. Elsewhere another program can, and reading past the new end then
    /// ends the process, as for every program there that maps files; the
    /// engine's own writers replace files instead (the module's rule).
    pub fn map(file: &std::fs::File) -> Option<Self> {
        if !holds_still(file) || file.metadata().ok()?.len() == 0 {
            return None;
        }
        // SAFETY: the file is not written in place while mapped (the module's
        // rule).
        let map = unsafe { memmap2::Mmap::map(file) }.ok()?;
        Some(Self(Arc::new(map)))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The elements stored in the byte `range` of the file: `None` when the
    /// range lies outside it, is no whole number of elements, or is not
    /// aligned for them.
    ///
    /// # Safety
    /// Any bytes must be a valid `T` (no invalid bit patterns).
    pub unsafe fn slice<T: Pod>(&self, range: Range<usize>) -> Option<SharedSlice<T>> {
        let bytes = self.0.get(range)?;
        let size = std::mem::size_of::<T>();
        if size == 0
            || bytes.len() % size != 0
            || bytes.as_ptr().align_offset(std::mem::align_of::<T>()) != 0
        {
            return None;
        }
        Some(SharedSlice(Repr::Mapped {
            data: bytes.as_ptr().cast(),
            len: bytes.len() / size,
            file: self.clone(),
        }))
    }

    /// The file's bytes in `range`, shared.
    pub fn bytes(&self, range: Range<usize>) -> Option<SharedSlice<u8>> {
        // SAFETY: any byte is a valid `u8`.
        unsafe { self.slice(range) }
    }
}

/// The bytes this process may still write to the disk that holds the folder
/// `dir`; `None` where that is not known.
#[doc(hidden)]
#[cfg(windows)]
pub fn free_space(dir: &std::path::Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let name: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0;
    // SAFETY: `name` ends in a zero, `available` is writable, and the others may
    // be null.
    let known = unsafe {
        GetDiskFreeSpaceExW(
            name.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (known != 0).then_some(available)
}

#[doc(hidden)]
#[cfg(unix)]
#[allow(clippy::unnecessary_cast)] // The fields' types differ between systems.
pub fn free_space(dir: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: plain data, for which zeros are valid.
    let mut info: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `name` ends in a zero and `info` is writable.
    let known = unsafe { libc::statvfs(name.as_ptr(), &mut info) } == 0;
    known.then(|| (info.f_bavail as u64).saturating_mul(info.f_frsize as u64))
}

#[doc(hidden)]
#[cfg(not(any(windows, unix)))]
pub fn free_space(_: &std::path::Path) -> Option<u64> {
    None
}

/// The memory this machine has, in bytes; `None` where that is not known.
#[doc(hidden)]
#[cfg(windows)]
pub fn machine_memory() -> Option<u64> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut u64) -> i32;
    }
    // MEMORYSTATUSEX: two 32-bit fields (its size, 64, and the load), then seven
    // 64-bit ones, the first of them the memory there is.
    let mut status = [0u64; 8];
    status[0] = u64::from(64u32.to_le());
    // SAFETY: `status` has the structure's size and alignment and is writable.
    let known = unsafe { GlobalMemoryStatusEx(status.as_mut_ptr()) };
    (known != 0).then_some(status[1])
}

#[doc(hidden)]
#[cfg(unix)]
pub fn machine_memory() -> Option<u64> {
    // SAFETY: `sysconf` only reads its argument.
    let (pages, size) =
        unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    let (pages, size) = (u64::try_from(pages).ok()?, u64::try_from(size).ok()?);
    pages.checked_mul(size).filter(|bytes| *bytes > 0)
}

#[doc(hidden)]
#[cfg(not(any(windows, unix)))]
pub fn machine_memory() -> Option<u64> {
    None
}

/// Whether `file` is on a disk of this machine.
#[cfg(windows)]
fn holds_still(file: &std::fs::File) -> bool {
    use std::os::windows::io::AsRawHandle;
    const FILE_REMOTE_PROTOCOL_INFO: i32 = 13;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            file: *mut std::ffi::c_void,
            class: i32,
            info: *mut std::ffi::c_void,
            size: u32,
        ) -> i32;
    }
    // Larger than the structure (116 bytes), and aligned for it.
    let mut info = [0u64; 32];
    // SAFETY: `info` is writable for the size given; the handle is open. The
    // query answers only for a file reached over a network protocol.
    let remote = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_REMOTE_PROTOCOL_INFO,
            info.as_mut_ptr().cast(),
            std::mem::size_of_val(&info) as u32,
        )
    };
    remote == 0
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn holds_still(file: &std::fs::File) -> bool {
    use std::os::fd::AsRawFd;
    // Of `linux/magic.h` and the file systems' own headers. A FUSE one may be
    // anything, a remote one included.
    const NOT_LOCAL: [u32; 9] = [
        0x0000_6969, // NFS
        0x0000_517b, // SMB
        0xfe53_4d42, // SMB2
        0xff53_4d42, // CIFS
        0x0102_1997, // 9P
        0x00c3_6400, // Ceph
        0x5346_414f, // AFS
        0x6b41_4653, // AFS (kernel client)
        0x6573_5546, // FUSE
    ];
    // SAFETY: plain data, filled in by the call.
    let mut info: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the descriptor is open and `info` is writable.
    let known = unsafe { libc::fstatfs(file.as_raw_fd(), &mut info) } == 0;
    known && !NOT_LOCAL.contains(&(info.f_type as u32))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn holds_still(file: &std::fs::File) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: plain data, filled in by the call.
    let mut info: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the descriptor is open and `info` is writable.
    let known = unsafe { libc::fstatfs(file.as_raw_fd(), &mut info) } == 0;
    known && info.f_flags & libc::MNT_LOCAL as u32 != 0
}

#[cfg(not(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios"
)))]
fn holds_still(_file: &std::fs::File) -> bool {
    false
}

enum Repr<T> {
    /// The vector as it was built: making a slice of it copies nothing.
    Heap(Arc<Vec<T>>),
    Mapped {
        /// Into `file`'s mapping, which does not move.
        data: *const T,
        len: usize,
        file: MappedFile,
    },
}

/// Elements held once and shared by every clone (see the module docs). Reads
/// as a `[T]`; made from a `Vec`, without a copy, or by [`MappedFile::slice`].
pub struct SharedSlice<T>(Repr<T>);

// SAFETY: a mapped slice is a shared read-only view of `T`s (`Pod`, plain
// data), kept alive by the mapping it holds, as an `Arc<[T]>` would be.
unsafe impl<T: Send + Sync> Send for SharedSlice<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for SharedSlice<T> {}

impl<T> SharedSlice<T> {
    /// Whether a file backs it, rather than the heap.
    pub fn is_mapped(&self) -> bool {
        matches!(self.0, Repr::Mapped { .. })
    }

    /// Bytes of process memory it holds: none when a file backs it.
    pub fn heap_bytes(&self) -> usize {
        match &self.0 {
            Repr::Heap(data) => data.capacity() * std::mem::size_of::<T>(),
            Repr::Mapped { .. } => 0,
        }
    }

    /// Reads every page in, so that reading the slice next does not wait for
    /// the disk. For a worker, before the slice reaches a thread that must not
    /// wait; nothing to do on the heap.
    pub fn touch(&self) {
        const PAGE: usize = 4096;
        if let Repr::Mapped { data, len, .. } = &self.0 {
            let bytes = len * std::mem::size_of::<T>();
            for at in (0..bytes).step_by(PAGE).chain(bytes.checked_sub(1)) {
                // SAFETY: `at` lies within the mapped slice.
                unsafe { std::ptr::read_volatile(data.cast::<u8>().add(at)) };
            }
        }
    }

    /// Whether both are the same elements in memory, not equal ones.
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        std::ptr::eq(a.as_ptr_range().start, b.as_ptr_range().start) && a.len() == b.len()
    }
}

impl SharedSlice<u8> {
    /// The bytes in `range`, as [`Self::cast`] gives them.
    pub fn part(&self, range: Range<usize>) -> Option<Self> {
        // SAFETY: any byte is a valid `u8`.
        unsafe { self.cast(range) }
    }

    /// The elements stored in the byte `range`, sharing this slice's file; a
    /// copy when it is on the heap. `None` as [`MappedFile::slice`] says.
    ///
    /// # Safety
    /// Any bytes must be a valid `T` (no invalid bit patterns).
    pub unsafe fn cast<T: Pod>(&self, range: Range<usize>) -> Option<SharedSlice<T>> {
        let bytes = self.get(range)?;
        if let Repr::Mapped { file, .. } = &self.0 {
            let start = bytes.as_ptr() as usize - file.0.as_ptr() as usize;
            return file.slice(start..start + bytes.len());
        }
        let size = std::mem::size_of::<T>();
        if size == 0 || bytes.len() % size != 0 {
            return None;
        }
        let mut out = Vec::<T>::with_capacity(bytes.len() / size);
        // SAFETY: the vector has room for the bytes, which the caller says are `T`s.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast(), bytes.len());
            out.set_len(bytes.len() / size);
        }
        Some(out.into())
    }
}

impl<T> Deref for SharedSlice<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match &self.0 {
            Repr::Heap(data) => data,
            // SAFETY: `MappedFile::slice` checked bounds, size and alignment, its
            // caller that the bytes are `T`s; `file` keeps the mapping alive.
            Repr::Mapped { data, len, .. } => unsafe { std::slice::from_raw_parts(*data, *len) },
        }
    }
}

impl<T> Clone for SharedSlice<T> {
    fn clone(&self) -> Self {
        Self(match &self.0 {
            Repr::Heap(data) => Repr::Heap(Arc::clone(data)),
            Repr::Mapped { data, len, file } => Repr::Mapped {
                data: *data,
                len: *len,
                file: file.clone(),
            },
        })
    }
}

impl<T> Default for SharedSlice<T> {
    fn default() -> Self {
        Self(Repr::Heap(Arc::default()))
    }
}

impl<T> From<Vec<T>> for SharedSlice<T> {
    fn from(data: Vec<T>) -> Self {
        Self(Repr::Heap(Arc::new(data)))
    }
}

impl<T: Clone> From<&[T]> for SharedSlice<T> {
    fn from(data: &[T]) -> Self {
        data.to_vec().into()
    }
}

impl<T> FromIterator<T> for SharedSlice<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        iter.into_iter().collect::<Vec<T>>().into()
    }
}

impl<T> AsRef<[T]> for SharedSlice<T> {
    fn as_ref(&self) -> &[T] {
        self
    }
}

impl<'a, T> IntoIterator for &'a SharedSlice<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: PartialEq> PartialEq for SharedSlice<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for SharedSlice<T> {}

impl<T: std::fmt::Debug> std::fmt::Debug for SharedSlice<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&**self, f)
    }
}
