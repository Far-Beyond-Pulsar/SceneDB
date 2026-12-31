//! The diff of a segment's block: which objects its slots hold, and what changed in their records.
//!
//! ```text
//! version  u8     its low byte
//! age      u8     how many versions back the one it builds on is, 0 for none; the high bit: objects changed
//! frame, cell     only without one to build on: a varint, and three signed ones
//! changed  mask   the slots whose record changed
//! moved    mask   only if objects changed: the slots that hold another one now, or none
//! then for each of these slots, in order: the id if it moved, and the runs of its diff if it changed
//! ```
//!
//! A slot with another object than before starts from the record at rest, not from the old object's.

use super::plan::Plan;
use pulsar_scenedb::stream::FrameKey;
use super::wire::{put_id, put_mask, put_varint, unzigzag, zigzag, Reader};
use super::{diff, Cell, NetId, ReadError, HISTORY};

const MOVED: u8 = 0x80;

/// The objects of a segment at one version, and their records one after another. Slots past the end are empty.
#[derive(Clone, Copy)]
pub(super) struct Block<'a> {
    pub ids: &'a [NetId],
    pub bytes: &'a [u8],
}

impl<'a> Block<'a> {
    pub const EMPTY: Block<'static> = Block { ids: &[], bytes: &[] };

    #[inline]
    fn id(&self, slot: usize) -> NetId {
        self.ids.get(slot).copied().unwrap_or_default()
    }

    #[inline]
    pub fn record(&self, slot: usize, plan: &Plan) -> &'a [u8] {
        &self.bytes[slot * plan.stride..][..plan.stride]
    }
}

/// Which cell a segment is of.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Spot {
    pub frame: FrameKey,
    pub cell: Cell,
}

/// The same as [`Block`], owned.
#[derive(Clone, Default)]
pub(super) struct OwnBlock {
    pub ids: Vec<NetId>,
    pub bytes: Vec<u8>,
}

impl OwnBlock {
    pub fn view(&self) -> Block<'_> {
        Block { ids: &self.ids, bytes: &self.bytes }
    }
}

/// Append the diff that makes `new`, which is `version`, of `base`: its age and the block. Appends nothing when
/// both are the same.
pub(super) fn write(plan: &Plan, spot: Spot, version: u32, new: Block<'_>, base: Option<(u32, Block<'_>)>, out: &mut Vec<u8>) {
    let (age, old) = base.unwrap_or((0, Block::EMPTY));
    let (mut changed, mut moved) = (0u32, 0u32);
    let from = |slot: usize, now: NetId| if old.id(slot) == now { old.record(slot, plan) } else { &plan.rest[..] };
    for slot in 0..new.ids.len().max(old.ids.len()) {
        let now = new.id(slot);
        moved |= u32::from(now != old.id(slot)) << slot;
        if !now.is_none() {
            changed |= u32::from(new.record(slot, plan) != from(slot, now)) << slot;
        }
    }
    if changed | moved == 0 {
        return;
    }
    out.push(version as u8);
    out.push(age as u8 | if moved != 0 { MOVED } else { 0 });
    if age == 0 {
        put_varint(out, spot.frame.0);
        spot.cell.0.into_iter().for_each(|place| put_varint(out, zigzag(place).into()));
    }
    put_mask(out, changed, plan.slots);
    if moved != 0 {
        put_mask(out, moved, plan.slots);
    }
    let mut left = changed | moved;
    while left != 0 {
        let slot = left.trailing_zeros() as usize;
        left &= left - 1;
        let now = new.id(slot);
        if moved >> slot & 1 == 1 {
            put_id(out, now);
        }
        if changed >> slot & 1 == 1 {
            diff::write(new.record(slot, plan), from(slot, now), plan.size, out);
        }
    }
}

/// The head of a diff.
#[derive(Clone, Copy, Debug)]
pub(super) struct Head {
    pub version: u8,
    /// 0: it builds on nothing, and `spot` says where the segment is.
    pub age: u8,
    pub spot: Spot,
    changed: u32,
    moved: u32,
}

impl Head {
    /// Read the head, and check that everything after it is inside the records: `from` is then at the first
    /// byte after the diff. The second reader is at the first after the head, for [`Head::apply`].
    pub fn read<'a>(plan: &Plan, from: &mut Reader<'a>) -> Result<(Self, Reader<'a>), ReadError> {
        let (version, second) = (from.u8()?, from.u8()?);
        let age = second & !MOVED;
        if u32::from(age) >= HISTORY {
            return Err(ReadError::Invalid);
        }
        let mut spot = Spot::default();
        if age == 0 {
            spot.frame = FrameKey(from.varint()?);
            for place in &mut spot.cell.0 {
                *place = unzigzag(from.u32()?);
            }
        }
        let changed = from.mask(plan.slots)?;
        let moved = if second & MOVED != 0 { from.mask(plan.slots)? } else { 0 };
        let body = Reader::new(from.rest());
        let mut left = changed | moved;
        while left != 0 {
            let slot = left.trailing_zeros();
            left &= left - 1;
            let gone = moved >> slot & 1 == 1 && from.id()?.is_none();
            if changed >> slot & 1 == 1 {
                if gone {
                    return Err(ReadError::Invalid);
                }
                diff::check(from, plan.size)?;
            }
        }
        Ok((Self { version, age, spot, changed, moved }, body))
    }

    /// Whether the diff only changes objects that `block` holds.
    pub fn fits(&self, block: Block<'_>) -> bool {
        let there = |slot: usize| !block.id(slot).is_none();
        (0..32).filter(|slot| (self.changed & !self.moved) >> slot & 1 == 1).all(there)
    }

    /// Bring `block`, which the diff [`fits`](Head::fits), to this version.
    pub fn apply(&self, plan: &Plan, body: &mut Reader<'_>, block: &mut OwnBlock) -> Result<(), ReadError> {
        let slots = 32 - (self.changed | self.moved).leading_zeros() as usize;
        if block.ids.len() < slots {
            block.ids.resize(slots, NetId::NONE);
            block.bytes.resize(slots * plan.stride, 0);
        }
        let mut left = self.changed | self.moved;
        while left != 0 {
            let slot = left.trailing_zeros() as usize;
            left &= left - 1;
            let record = &mut block.bytes[slot * plan.stride..][..plan.stride];
            if self.moved >> slot & 1 == 1 {
                block.ids[slot] = body.id()?;
                record.copy_from_slice(&plan.rest);
            }
            if self.changed >> slot & 1 == 1 {
                diff::apply(body, plan.size, &mut record[..plan.size])?;
            }
        }
        Ok(())
    }
}
