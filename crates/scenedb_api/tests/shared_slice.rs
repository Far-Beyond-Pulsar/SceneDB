//! [`SharedSlice`]: heap and mapped slices read the same, a mapped one holds
//! no memory of its own, and a file can be replaced while it is mapped.

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::{MappedFile, SharedSlice};
use std::io::Write;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("scenedb-shared-slice-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn write(path: &PathBuf, numbers: impl IntoIterator<Item = u32>) {
    let bytes: Vec<u8> = numbers.into_iter().flat_map(u32::to_le_bytes).collect();
    std::fs::File::create(path)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
}

fn map(path: &PathBuf) -> Option<MappedFile> {
    MappedFile::map(&std::fs::File::open(path).unwrap())
}

#[test]
fn a_heap_slice_is_shared_and_counts_its_bytes() {
    let slice: SharedSlice<u32> = vec![1, 2, 3].into();
    let clone = slice.clone();
    assert_eq!(&*clone, &[1, 2, 3]);
    assert!(SharedSlice::ptr_eq(&slice, &clone));
    assert!(!slice.is_mapped());
    assert_eq!(slice.heap_bytes(), 12);
    slice.touch();
}

#[cfg(windows)]
#[test]
fn a_mapped_slice_reads_the_file_and_holds_no_heap() {
    let path = scratch("read.bin");
    write(&path, 0..10_000);
    let file = map(&path).expect("mapped");
    // SAFETY: any bytes are a valid u32.
    let slice = unsafe { file.slice::<u32>(8..file.len()) }.expect("aligned");
    drop(file);
    slice.touch();
    let clone = slice.clone();
    drop(slice);
    assert!(clone.iter().copied().eq(2..10_000));
    assert!(clone.is_mapped());
    assert_eq!(clone.heap_bytes(), 0);
}

#[cfg(windows)]
#[test]
fn a_range_that_is_not_whole_aligned_elements_is_refused() {
    let path = scratch("refuse.bin");
    write(&path, 0..16);
    let file = map(&path).expect("mapped");
    // SAFETY: any bytes are a valid u32.
    unsafe {
        assert!(file.slice::<u32>(1..5).is_none(), "misaligned");
        assert!(file.slice::<u32>(0..6).is_none(), "not whole elements");
        assert!(file.slice::<u32>(0..68).is_none(), "past the end");
        assert_eq!(file.slice::<u32>(64..64).expect("empty").len(), 0);
    }
}

/// How an import replaces an asset something still shows: a new file renamed
/// over the name. The mapping keeps the old contents; the name has the new.
#[cfg(windows)]
#[test]
fn a_mapped_file_is_replaced_and_deleted_under_its_mapping() {
    let (path, next) = (scratch("replace.bin"), scratch("replace.tmp"));
    write(&path, [1; 4096]);
    let old = map(&path).unwrap().bytes(0..4 * 4096).unwrap();
    write(&next, [2; 4096]);
    std::fs::rename(&next, &path).expect("replaced while mapped");
    let new = map(&path).unwrap().bytes(0..4 * 4096).unwrap();
    assert_eq!((old[0], old[4 * 4095]), (1, 1));
    assert_eq!((new[0], new[4 * 4095]), (2, 2));
    std::fs::remove_file(&path).expect("deleted while mapped");
    assert_eq!(new[4], 2);
}
