//! The implementation of [`pulsar_scenedb::cells::world`]; its module docs say what goes where.

#[allow(unused_imports)]
pub use pulsar_scenedb::cells::world::*;

mod mirror;
mod publisher;
mod schema;

/// The value that says what an object is: its owner, and which components it has. The fields' follow it.
const SELF: u16 = 0;

/// Some of a schema's kinds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Kinds([u64; MAX_COMPONENTS / 64]);

impl Kinds {
    const ALL: Kinds = Kinds([u64::MAX; MAX_COMPONENTS / 64]);

    fn has(&self, kind: usize) -> bool {
        self.0[kind / 64] >> (kind % 64) & 1 == 1
    }

    fn set(&mut self, kind: usize, there: bool) {
        let bit = 1 << (kind % 64);
        if there {
            self.0[kind / 64] |= bit;
        } else {
            self.0[kind / 64] &= !bit;
        }
    }
}

/// The bytes of [`SELF`]: the owner plus one as four bytes, then the kinds without the zeros at the end.
fn write_self(owner: Option<u32>, kinds: &Kinds, out: &mut Vec<u8>) {
    out.extend_from_slice(&owner.map_or(0, |owner| owner.wrapping_add(1)).to_le_bytes());
    out.extend(kinds.0.iter().flat_map(|word| word.to_le_bytes()));
    while out.len() > 4 && out.last() == Some(&0) {
        out.pop();
    }
}

fn read_self(bytes: &[u8]) -> Option<(Option<u32>, Kinds)> {
    let (owner, rest) = bytes.split_first_chunk::<4>()?;
    let mut kinds = Kinds::default();
    if rest.len() > MAX_COMPONENTS / 8 {
        return None;
    }
    for (at, byte) in rest.iter().enumerate() {
        kinds.0[at / 8] |= u64::from(*byte) << (at % 8 * 8);
    }
    Some((u32::from_le_bytes(*owner).checked_sub(1), kinds))
}

pub(crate) const API_CELLS_WORLD_FREE: CellsWorldFreeFns = CellsWorldFreeFns {
    new_schema: schema::make,
    schema_fingerprint: schema::fingerprint,
    new_world_publisher: |schema, server| Box::new(publisher::State::new(schema, server)),
    new_world_mirror: |schema, player| Box::new(mirror::State::new(schema, player)),
};
