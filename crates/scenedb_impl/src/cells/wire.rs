//! Reading that cannot leave the datagram, and the numbers that are written in as few bytes as they need.

use super::{NetId, ReadError};

pub(super) fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Bytes [`put_varint`] writes.
pub(super) fn varint_len(v: u64) -> usize {
    (64 - (v | 1).leading_zeros() as usize).div_ceil(7)
}

pub(super) fn zigzag(v: i32) -> u32 {
    (v << 1 ^ v >> 31) as u32
}

pub(super) fn unzigzag(v: u32) -> i32 {
    (v >> 1) as i32 ^ -((v & 1) as i32)
}

/// The server's number is left out while it is 0, as in a world with one server.
pub(super) fn put_id(out: &mut Vec<u8>, id: NetId) {
    put_varint(out, id.object() << 1 | u64::from(id.server() != 0));
    if id.server() != 0 {
        put_varint(out, id.server().into());
    }
}

pub(super) struct Reader<'a> {
    left: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { left: bytes }
    }

    /// What was not read yet.
    pub fn rest(&self) -> &'a [u8] {
        self.left
    }

    pub fn is_done(&self) -> bool {
        self.left.is_empty()
    }

    #[inline]
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], ReadError> {
        let (taken, left) = self.left.split_at_checked(n).ok_or(ReadError::Short)?;
        self.left = left;
        Ok(taken)
    }

    #[inline]
    pub fn u8(&mut self) -> Result<u8, ReadError> {
        let (&first, left) = self.left.split_first().ok_or(ReadError::Short)?;
        self.left = left;
        Ok(first)
    }

    pub fn varint(&mut self) -> Result<u64, ReadError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.u8()?;
            // The tenth byte has room for one bit.
            if shift == 63 && b > 1 {
                return Err(ReadError::Invalid);
            }
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(ReadError::Invalid)
    }

    pub fn u32(&mut self) -> Result<u32, ReadError> {
        u32::try_from(self.varint()?).map_err(|_| ReadError::Invalid)
    }

    pub fn id(&mut self) -> Result<NetId, ReadError> {
        let first = self.varint()?;
        let object = first >> 1;
        if object >> NetId::OBJECT_BITS != 0 {
            return Err(ReadError::Invalid);
        }
        let server = match first & 1 {
            0 => 0,
            _ => u16::try_from(self.varint()?).map_err(|_| ReadError::Invalid)?,
        };
        Ok(NetId::new(server, object))
    }

    /// As many bits as a segment has slots, the first slot lowest.
    pub fn mask(&mut self, slots: usize) -> Result<u32, ReadError> {
        let bytes = self.take(slots.div_ceil(8))?;
        let mask = bytes.iter().rev().fold(0u64, |mask, &byte| mask << 8 | u64::from(byte));
        if mask >> slots != 0 {
            return Err(ReadError::Invalid);
        }
        Ok(mask as u32)
    }
}

pub(super) fn put_mask(out: &mut Vec<u8>, mask: u32, slots: usize) {
    out.extend_from_slice(&mask.to_le_bytes()[..slots.div_ceil(8)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_ids_come_back() {
        for v in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            let mut out = Vec::new();
            put_varint(&mut out, v);
            assert_eq!(out.len(), varint_len(v));
            assert_eq!(Reader::new(&out).varint(), Ok(v));
            assert_eq!(Reader::new(&out[..out.len() - 1]).varint(), Err(ReadError::Short));
        }
        for v in [0, -1, 1, i32::MIN, i32::MAX] {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
        for id in [NetId::NONE, NetId::new(0, 5), NetId::new(3, 5), NetId::new(u16::MAX, (1 << 48) - 1)] {
            let mut out = Vec::new();
            put_id(&mut out, id);
            assert_eq!(Reader::new(&out).id(), Ok(id));
        }
    }

    #[test]
    fn what_cannot_be_is_refused() {
        assert_eq!(Reader::new(&[0xff; 11]).varint(), Err(ReadError::Invalid));
        assert_eq!(Reader::new(&[0xff, 0xff, 0xff, 0xff, 0x7f]).u32(), Err(ReadError::Invalid));
        // An object number of more than 48 bits.
        let mut out = Vec::new();
        put_varint(&mut out, 1 << 49);
        assert_eq!(Reader::new(&out).id(), Err(ReadError::Invalid));
        // A slot that the segment does not have.
        assert_eq!(Reader::new(&[0, 0b0001_0000]).mask(12), Err(ReadError::Invalid));
        assert_eq!(Reader::new(&[1, 0b0000_1000]).mask(12), Ok(0x801));
    }
}
