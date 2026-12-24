//! What objects say of themselves besides their record: values of any size that change now and then (health, a
//! name, whether a door is open).
//!
//! A [`ValueSet`] holds the values that travel together: those of the objects of one segment, those every player
//! gets, or those only one player may see. It remembers at which version each value last changed, so what a
//! player needs is what changed after the version it acknowledged. No old value is kept, and one that changed
//! five times while datagrams were lost is sent once, as it is now.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use super::wire::{put_id, put_varint, Reader};
use super::{NetId, ReadError, HISTORY};

/// The diffs of one version, each made once whoever asks for it, by the age of the version it builds on. Age 0
/// builds on nothing.
#[derive(Default)]
pub(super) struct Diffs {
    made: u32,
    bytes: Vec<u8>,
    spans: [(u32, u32); HISTORY as usize],
}

impl Diffs {
    pub fn clear(&mut self) {
        self.made = 0;
        self.bytes.clear();
    }

    /// Empty when there is nothing to say.
    #[inline]
    pub fn get(&self, age: u32) -> &[u8] {
        let (from, to) = self.spans[age as usize];
        &self.bytes[from as usize..to as usize]
    }

    /// `make` appends the diff of each age in the mask `asked` that is not made yet.
    pub fn make(&mut self, asked: u32, mut make: impl FnMut(u32, &mut Vec<u8>)) {
        let mut left = asked & !self.made;
        self.made |= left;
        while left != 0 {
            let age = left.trailing_zeros();
            left &= left - 1;
            let from = self.bytes.len() as u32;
            make(age, &mut self.bytes);
            self.spans[age as usize] = (from, self.bytes.len() as u32);
        }
    }
}

/// The ages somebody wants the diff of.
#[derive(Default)]
pub(super) struct Asked(AtomicU32);

impl Asked {
    #[inline]
    pub fn ask(&self, age: u32) {
        let bit = 1 << age;
        // Most ask for what is asked for already: a load keeps the line shared.
        if self.0.load(Ordering::Relaxed) & bit == 0 {
            self.0.fetch_or(bit, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn take(&mut self) -> u32 {
        std::mem::take(self.0.get_mut())
    }
}

struct Entry {
    object: NetId,
    field: u16,
    /// The set's version when it last changed.
    changed: u32,
    bytes: Arc<[u8]>,
}

/// Values that travel together.
#[derive(Default)]
pub(super) struct ValueSet {
    /// Rises by one in every tick in which a value changed.
    pub version: u32,
    /// The turn in which it last rose. Turns count from 1.
    rose: u64,
    entries: Vec<Entry>,
    pub diffs: Diffs,
}

impl ValueSet {
    pub fn set(&mut self, turn: u64, object: NetId, field: u16, bytes: Arc<[u8]>) {
        if self.rose != turn {
            self.rose = turn;
            self.version += 1;
            self.diffs.clear();
        }
        let entry = Entry { object, field, changed: self.version, bytes };
        match self.entries.binary_search_by_key(&(object, field), |e| (e.object, e.field)) {
            Ok(at) => self.entries[at] = entry,
            Err(at) => self.entries.insert(at, entry),
        }
    }

    /// Nobody is told: who had the values forgets them with the object.
    pub fn remove(&mut self, object: NetId, field: Option<u16>) {
        self.entries.retain(|e| e.object != object || field.is_some_and(|field| field != e.field));
        self.diffs.clear();
    }

    /// The version `acked` as an age, 0 when everything has to be said.
    pub fn age(&self, acked: u32) -> u32 {
        match self.version.wrapping_sub(acked) {
            age if acked != 0 && age < HISTORY => age,
            _ => 0,
        }
    }

    /// Make the diffs of the ages in the mask `asked`.
    pub fn encode(&mut self, asked: u32) {
        let Self { version, entries, diffs, .. } = self;
        diffs.make(asked, |age, out| {
            let base = if age == 0 { 0 } else { *version - age };
            for entry in entries.iter().filter(|entry| entry.changed > base) {
                put_id(out, entry.object);
                put_varint(out, entry.field.into());
                put_varint(out, entry.bytes.len() as u64);
                out.extend_from_slice(&entry.bytes);
            }
        });
    }
}

fn read_value<'a>(from: &mut Reader<'a>) -> Result<(NetId, u16, &'a [u8]), ReadError> {
    let object = from.id()?;
    let field = u16::try_from(from.varint()?).map_err(|_| ReadError::Invalid)?;
    let length = usize::try_from(from.varint()?).map_err(|_| ReadError::Short)?;
    Ok((object, field, from.take(length)?))
}

/// Read values: `each(object, field, bytes)`.
pub(super) fn read_values(values: &[u8], mut each: impl FnMut(NetId, u16, &[u8])) -> Result<(), ReadError> {
    let mut from = Reader::new(values);
    while !from.is_done() {
        let (object, field, bytes) = read_value(&mut from)?;
        each(object, field, bytes);
    }
    Ok(())
}

/// Cut values into parts of at most `most` bytes, except that a value longer than that is a part of its own.
pub(super) fn split_values(values: &[u8], most: usize, mut part: impl FnMut(&[u8])) {
    let mut from = Reader::new(values);
    let (mut start, mut end) = (0, 0);
    // They were written here, so they read to their end.
    while !from.is_done() && read_value(&mut from).is_ok() {
        let next = values.len() - from.rest().len();
        if next - start > most && end > start {
            part(&values[start..end]);
            start = end;
        }
        end = next;
    }
    if end > start {
        part(&values[start..end]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(object: u64) -> NetId {
        NetId::new(1, object)
    }

    fn said(set: &mut ValueSet, acked: u32) -> Vec<(u64, u16, Vec<u8>)> {
        let age = set.age(acked);
        set.encode(1 << age);
        let mut read = Vec::new();
        read_values(set.diffs.get(age), |object, field, bytes| read.push((object.object(), field, bytes.to_vec())))
            .expect("values that were written here");
        read
    }

    #[test]
    fn a_player_is_told_what_changed_since_and_only_as_it_is_now() {
        let mut set = ValueSet::default();
        set.set(1, id(7), 0, [1].into());
        set.set(1, id(7), 1, [2].into());
        set.set(1, id(9), 0, [3].into());
        assert_eq!(set.version, 1);
        for new in [4, 5, 6] {
            set.set(new, id(7), 1, [new as u8].into());
        }
        assert_eq!(set.version, 4);
        assert_eq!(said(&mut set, 1), [(7, 1, vec![6])]);
        let all = [(7, 0, vec![1]), (7, 1, vec![6]), (9, 0, vec![3])];
        assert_eq!(said(&mut set, 0), all);
        set.remove(id(7), None);
        assert_eq!(said(&mut set, 0), all[2..]);
        // Who is far behind is told everything.
        for new in 0..100 {
            set.set(10 + new, id(9), 0, [new as u8].into());
        }
        assert_eq!(set.age(3), 0);
    }

    #[test]
    fn long_values_are_cut_between_two() {
        let mut set = ValueSet::default();
        for field in 0..5 {
            set.set(1, id(1), field, vec![field as u8; 40].into());
        }
        set.set(1, id(1), 9, vec![9; 500].into());
        set.encode(1);
        let (mut parts, mut fields) = (Vec::new(), Vec::new());
        split_values(set.diffs.get(0), 100, |part| {
            parts.push(part.len());
            read_values(part, |_, field, _| fields.push(field)).expect("whole values");
        });
        assert_eq!(fields, [0, 1, 2, 3, 4, 9]);
        assert_eq!(parts.len(), 4);
        assert!(parts[..3].iter().all(|&length| length <= 100));
    }

    #[test]
    fn a_value_that_is_cut_off_is_refused() {
        assert_eq!(read_values(&[2, 0, 5, 1], |_, _, _| panic!("there is no value")), Err(ReadError::Short));
    }
}
