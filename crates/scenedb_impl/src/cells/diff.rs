//! The bytes that differ between two records, with their offsets.
//!
//! A diff is a list of *runs*. A record of up to 32 bytes has runs with one byte of head: five bits of offset,
//! one that says it is the last run, two of length (1 to 4). A larger record has two: the offset, then the last
//! bit and seven bits of length (1 to 128).

use super::wire::Reader;
use super::ReadError;

/// Largest record whose runs have a head of one byte.
const SHORT: usize = 32;
const SHORT_RUN: usize = 4;
const LONG_RUN: usize = 128;

/// The most bytes the diff of a record of this size takes.
pub(super) const fn worst(size: usize) -> usize {
    if size <= SHORT {
        size + size.div_ceil(SHORT_RUN)
    } else {
        // What would be longer than the whole record is sent as the whole record.
        size + 2 * size.div_ceil(LONG_RUN)
    }
}

/// One bit for each byte of `word` that is not 0, the lowest byte first.
#[inline]
fn set_bytes(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let high = (((word & LOW) + LOW) | word) & !LOW;
    (high >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

#[inline]
fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("a whole word"))
}

/// Which bytes differ, in groups of 64. Both have the same length, in whole words.
#[inline]
fn differing(new: &[u8], old: &[u8]) -> [u64; 4] {
    let mut masks = [0; 4];
    for (at, (new, old)) in new.as_chunks::<8>().0.iter().zip(old.as_chunks::<8>().0).enumerate() {
        masks[at / 8] |= set_bytes(word(new) ^ word(old)) << (at % 8 * 8);
    }
    masks
}

/// Append what turns the record `old` into `new`: two that differ, of `size` bytes and padded with zeros to
/// whole words.
pub(super) fn write(new: &[u8], old: &[u8], size: usize, out: &mut Vec<u8>) {
    let start = out.len();
    let most = if size <= SHORT { SHORT_RUN } else { LONG_RUN };
    let mut last = start;
    for (group, mut mask) in differing(new, old).into_iter().enumerate() {
        while mask != 0 {
            let from = mask.trailing_zeros() as usize;
            let length = ((!(mask >> from)).trailing_zeros() as usize).min(most);
            // `length` is 64 when all are set: shift in two steps.
            mask &= !((u64::MAX >> (64 - length)) << from);
            last = put_head(group * 64 + from, length, size, out);
            out.extend_from_slice(&new[group * 64 + from..group * 64 + from + length]);
        }
    }
    if size > SHORT && out.len() - start > worst(size) {
        out.truncate(start);
        for (at, run) in new[..size].chunks(LONG_RUN).enumerate() {
            last = put_head(at * LONG_RUN, run.len(), size, out);
            out.extend_from_slice(run);
        }
    }
    out[last] |= if size <= SHORT { 0b100 } else { 0x80 };
}

/// Where the last bit goes.
#[inline]
fn put_head(offset: usize, length: usize, size: usize, out: &mut Vec<u8>) -> usize {
    if size <= SHORT {
        out.push((offset << 3 | (length - 1)) as u8);
    } else {
        out.push(offset as u8);
        out.push((length - 1) as u8);
    }
    out.len() - 1
}

/// The offset, the length and whether it is the last run.
#[inline]
fn head(from: &mut Reader<'_>, size: usize) -> Result<(usize, usize, bool), ReadError> {
    let first = from.u8()?;
    if size <= SHORT {
        return Ok((usize::from(first >> 3), usize::from(first & 0b11) + 1, first & 0b100 != 0));
    }
    let second = from.u8()?;
    Ok((first.into(), usize::from(second & 0x7f) + 1, second & 0x80 != 0))
}

/// Read past a diff of a record of `size` bytes. `Ok` means that [`apply`] stays inside the record. The runs
/// must be in order and apart, so a diff is never longer than what it can say.
#[inline]
pub(super) fn check(from: &mut Reader<'_>, size: usize) -> Result<(), ReadError> {
    let mut end = 0;
    loop {
        let (offset, length, last) = head(from, size)?;
        if offset < end || offset + length > size {
            return Err(ReadError::Invalid);
        }
        end = offset + length;
        from.take(length)?;
        if last {
            return Ok(());
        }
    }
}

/// Write the runs of a diff into `record`. One that [`check`] did not pass gives an error or a wrong record,
/// and still writes nothing outside `record`.
#[inline]
pub(super) fn apply(from: &mut Reader<'_>, size: usize, record: &mut [u8]) -> Result<(), ReadError> {
    loop {
        let (offset, length, last) = head(from, size)?;
        let to = record.get_mut(offset..offset + length).ok_or(ReadError::Invalid)?;
        to.copy_from_slice(from.take(length)?);
        if last {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn every_byte_that_is_set_has_its_bit() {
        for bits in 0..256u64 {
            for value in [1u8, 0x7f, 0x80, 0xff] {
                let bytes: [u8; 8] = std::array::from_fn(|i| if bits >> i & 1 == 1 { value } else { 0 });
                assert_eq!(set_bytes(u64::from_le_bytes(bytes)), bits);
            }
        }
    }

    /// Records of every size with a few or many changed bytes: the diff makes the new one, is as short as it
    /// says, and any cut or altered copy of it writes inside the record or nowhere.
    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn a_diff_makes_the_new_record_and_never_leaves_it() {
        let mut rng = StdRng::seed_from_u64(7);
        for round in 0..20_000 {
            let size = rng.gen_range(1..=256usize);
            let padded = size.next_multiple_of(8);
            let mut old = vec![0u8; padded];
            old[..size].iter_mut().for_each(|b| *b = rng.gen());
            let mut new = old.clone();
            for _ in 0..rng.gen_range(1..=size) {
                new[rng.gen_range(0..size)] = rng.gen();
            }
            if new == old {
                continue;
            }
            let mut out = Vec::new();
            write(&new, &old, size, &mut out);
            assert!(out.len() <= worst(size), "round {round}: {} of {size}", out.len());
            let mut read = Reader::new(&out);
            assert_eq!(check(&mut read, size), Ok(()));
            assert!(read.is_done());
            let mut made = old.clone();
            assert_eq!(apply(&mut Reader::new(&out), size, &mut made), Ok(()));
            assert_eq!(made, new);
            let cut = rng.gen_range(0..out.len());
            assert!(check(&mut Reader::new(&out[..cut]), size).is_err());
            let at = rng.gen_range(0..out.len());
            out[at] ^= rng.gen_range(1..=255u8);
            if check(&mut Reader::new(&out), size).is_ok() {
                assert_eq!(apply(&mut Reader::new(&out), size, &mut made[..size]), Ok(()));
            }
        }
    }

    #[test]
    fn a_run_past_the_record_is_refused() {
        // Offset 11, four bytes, last: 15 bytes of a record of 14.
        let run = [11 << 3 | 0b111, 1, 2, 3, 4];
        assert_eq!(check(&mut Reader::new(&run), 15), Ok(()));
        assert_eq!(check(&mut Reader::new(&run), 14), Err(ReadError::Invalid));
        // Two runs over the same bytes.
        assert_eq!(check(&mut Reader::new(&[0, 1, 0b100, 1]), 14), Err(ReadError::Invalid));
        assert_eq!(check(&mut Reader::new(&[250, 0x87, 0, 0, 0, 0, 0, 0, 0, 0]), 256), Err(ReadError::Invalid));
    }
}
