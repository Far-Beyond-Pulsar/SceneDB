//! The texture handle and the texture entry: the numbers a row stores and the
//! two words the GPU reads per texture.
//!
//! A row never holds a position in a bound array. It holds a **handle**, which
//! names a *virtual id* of a [`TextureStore`](crate::gpu::TextureStore); the
//! store keeps, per id, an **entry** that says which physical slot of the bound
//! table the texture is in right now (or none), plus the facts a read needs.
//! A texture can therefore be evicted and come back in another physical slot
//! with no row touched, and a row left behind by a released id reads the
//! fallback instead of another texture's texels.
//!
//! This module is the one copy of the bit layout. A reader's shader snippet is
//! generated from [`wgsl_constants`], never typed again.
//!
//! ```text
//! handle (u32):   bits 0..24 id | bits 24..32 generation        NONE_HANDLE = 0xFFFFFFFF
//!                 id 0 (generation 0) is the white fallback: always valid, never allocated
//! entry word 0:   bits  0..16 physical slot (0 = no texture bound)
//!                 bits 16..24 generation (a read whose handle differs is the fallback)
//!                 bits 24..27 sampler class (0 = the project's default, 1..=5 = anisotropy 1,2,4,8,16)
//!                 bits 27..30 mode (0 plain, 1 normal from two channels, 2 tiled)
//!                 bits 30..32 reserved, zero
//! entry word 1:   bits  0..5  first resident level of the chain
//!                 bits  5..32 payload (mode 2: see below)
//! ```
//!
//! # Tiled textures
//!
//! A tiled texture ([`MODE_TILED`], `TextureStore::register_tiled`) owns no physical slot of its
//! own: its entry's `physical` is the slot of the *page pool* (one texture of pages, shared by
//! every tiled texture of the store), and its **word 1 is not a level and a payload** but
//! ([`pack_tiled_word`]): the physical slot of the *page-table texture* (bits 20..32) and the base
//! of the texture's block in it ([`TILED_BASE_UNIT`] words a unit, bits 0..20). The reader's
//! shader finds the pool, the table and the block from the one entry it already fetched.
//! ```

/// Bits of a handle that name the id.
pub const HANDLE_ID_BITS: u32 = 24;
/// Mask of the id in a handle.
pub const HANDLE_ID_MASK: u32 = (1 << HANDLE_ID_BITS) - 1;
/// The handle that names no texture (id `0xFFFFFF` is never allocated).
pub const NONE_HANDLE: u32 = u32::MAX;
/// The most ids a store can hand out: ids `1..=MAX_TEXTURE_IDS` (id 0 is the
/// fallback, `0xFFFFFF` is [`NONE_HANDLE`]'s).
pub const MAX_TEXTURE_IDS: u32 = HANDLE_ID_MASK - 1;
/// Largest physical slot the entry can name (16 bits).
pub const PHYSICAL_SLOT_MAX: u32 = 0xFFFF;

/// Sampler classes: 0 is the project's own sampler, 1..=5 name an anisotropy.
pub const SAMPLER_CLASS_COUNT: u32 = 6;
/// Anisotropy of sampler classes 1..=5.
pub const SAMPLER_CLASS_ANISOTROPY: [u32; 5] = [1, 2, 4, 8, 16];

/// How a texture's texels become the value a read returns.
pub const MODE_PLAIN: u32 = 0;
/// A normal stored in two channels; the third is rebuilt by the reader.
pub const MODE_NORMAL_RG: u32 = 1;
/// A tiled texture: `payload` is the base of its page-table block.
pub const MODE_TILED: u32 = 2;
/// Largest mode the field holds.
pub const MODE_MAX: u32 = 7;

/// Bits of a tiled entry's word 1 that name the base of the texture's page-table block.
pub const TILED_BASE_BITS: u32 = 20;
/// Words a page-table block base counts in: a block starts on a multiple of this.
pub const TILED_BASE_UNIT: u32 = 4;
/// Bits of a tiled entry's word 1 that name the page-table texture's physical slot.
pub const TILED_TABLE_SLOT_BITS: u32 = 12;
/// The largest page-table block base, in [`TILED_BASE_UNIT`]s.
pub const TILED_BASE_MAX: u32 = (1 << TILED_BASE_BITS) - 1;
/// The largest physical slot of a page-table texture a tiled entry can name.
pub const TILED_TABLE_SLOT_MAX: u32 = (1 << TILED_TABLE_SLOT_BITS) - 1;

/// A tiled entry's word 1: the physical slot of the page-table texture and the base of the
/// texture's block in it, in [`TILED_BASE_UNIT`]s. `None` where either does not fit.
pub const fn pack_tiled_word(table_slot: u32, base_units: u32) -> Option<u32> {
    if table_slot > TILED_TABLE_SLOT_MAX || base_units > TILED_BASE_MAX {
        return None;
    }
    Some(base_units | (table_slot << TILED_BASE_BITS))
}

/// The page-table texture's physical slot and the block base (in [`TILED_BASE_UNIT`]s) a tiled
/// entry's word 1 names.
pub const fn unpack_tiled_word(word: u32) -> (u32, u32) {
    (word >> TILED_BASE_BITS, word & TILED_BASE_MAX)
}

/// Most levels a chain can have for [`TextureEntry::first_level`].
pub const FIRST_LEVEL_MAX: u32 = 31;
/// Payload bits and their largest value.
pub const PAYLOAD_BITS: u32 = 27;
pub const PAYLOAD_MAX: u32 = (1 << PAYLOAD_BITS) - 1;

/// The id a handle names.
#[inline]
pub const fn handle_id(handle: u32) -> u32 {
    handle & HANDLE_ID_MASK
}

/// The generation a handle was made with.
#[inline]
pub const fn handle_generation(handle: u32) -> u32 {
    handle >> HANDLE_ID_BITS
}

/// A handle from an id and a generation (only its low 8 bits are kept).
#[inline]
pub const fn pack_handle(id: u32, generation: u32) -> u32 {
    (id & HANDLE_ID_MASK) | ((generation & 0xFF) << HANDLE_ID_BITS)
}

/// The sampler class for an anisotropy: the class whose anisotropy is the
/// largest not above it (1 gives class 1, 2 gives 2, 3 gives 2, 16 and more give
/// 5); 0 for 0 (no preference: the project's own sampler).
pub const fn sampler_class_for_anisotropy(anisotropy: u32) -> u32 {
    match anisotropy {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

/// The anisotropy a sampler class stands for; `None` for class 0 (the project's
/// own) and for a number that is no class.
pub const fn anisotropy_of_sampler_class(class: u32) -> Option<u32> {
    match class {
        1..=5 => Some(SAMPLER_CLASS_ANISOTROPY[(class - 1) as usize]),
        _ => None,
    }
}

/// One texture's entry, unpacked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureEntry {
    /// Physical slot of the bound table; 0 when no texture is bound.
    pub physical: u32,
    /// Generation of the id this entry belongs to.
    pub generation: u32,
    pub sampler: u32,
    pub mode: u32,
    /// The first level of the chain the bound texture holds.
    pub first_level: u32,
    pub payload: u32,
}

impl TextureEntry {
    /// The two words the GPU reads.
    #[inline]
    pub const fn pack(self) -> [u32; 2] {
        [
            (self.physical & PHYSICAL_SLOT_MAX)
                | ((self.generation & 0xFF) << 16)
                | ((self.sampler & 0x7) << 24)
                | ((self.mode & 0x7) << 27),
            (self.first_level & 0x1F) | (self.payload << 5),
        ]
    }

    /// An entry from its two words.
    #[inline]
    pub const fn unpack(words: [u32; 2]) -> TextureEntry {
        TextureEntry {
            physical: words[0] & PHYSICAL_SLOT_MAX,
            generation: (words[0] >> 16) & 0xFF,
            sampler: (words[0] >> 24) & 0x7,
            mode: (words[0] >> 27) & 0x7,
            first_level: words[1] & 0x1F,
            payload: words[1] >> 5,
        }
    }
}

/// The WGSL constants of this layout, for a shader snippet to include: the
/// numbers above and nothing else, so the shader and the store cannot disagree.
pub fn wgsl_constants() -> String {
    format!(
        "const TEXTURE_HANDLE_ID_MASK: u32 = {}u;\n\
         const TEXTURE_HANDLE_GENERATION_SHIFT: u32 = {}u;\n\
         const TEXTURE_NONE_HANDLE: u32 = {}u;\n\
         const TEXTURE_ENTRY_PHYSICAL_MASK: u32 = {}u;\n\
         const TEXTURE_ENTRY_GENERATION_SHIFT: u32 = 16u;\n\
         const TEXTURE_ENTRY_SAMPLER_SHIFT: u32 = 24u;\n\
         const TEXTURE_ENTRY_MODE_SHIFT: u32 = 27u;\n\
         const TEXTURE_ENTRY_FIRST_LEVEL_MASK: u32 = 31u;\n\
         const TEXTURE_ENTRY_PAYLOAD_SHIFT: u32 = 5u;\n\
         const TEXTURE_MODE_PLAIN: u32 = {}u;\n\
         const TEXTURE_MODE_NORMAL_RG: u32 = {}u;\n\
         const TEXTURE_MODE_TILED: u32 = {}u;\n\
         const TEXTURE_TILED_BASE_BITS: u32 = {}u;\n\
         const TEXTURE_TILED_BASE_MASK: u32 = {}u;\n\
         const TEXTURE_TILED_BASE_UNIT: u32 = {}u;\n",
        HANDLE_ID_MASK,
        HANDLE_ID_BITS,
        NONE_HANDLE,
        PHYSICAL_SLOT_MAX,
        MODE_PLAIN,
        MODE_NORMAL_RG,
        MODE_TILED,
        TILED_BASE_BITS,
        TILED_BASE_MAX,
        TILED_BASE_UNIT,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_round_trips() {
        for (id, generation) in [(0, 0), (1, 0), (5, 255), (MAX_TEXTURE_IDS, 7), (0x123456, 0x9a)] {
            let handle = pack_handle(id, generation);
            assert_eq!(handle_id(handle), id);
            assert_eq!(handle_generation(handle), generation);
        }
        assert_eq!(handle_id(NONE_HANDLE), HANDLE_ID_MASK, "NONE names the id that is never allocated");
        assert!(MAX_TEXTURE_IDS < HANDLE_ID_MASK);
    }

    #[test]
    fn entry_round_trips_and_fields_do_not_overlap() {
        let entry = TextureEntry {
            physical: 0xABCD,
            generation: 0xEF,
            sampler: 5,
            mode: 2,
            first_level: 17,
            payload: PAYLOAD_MAX,
        };
        assert_eq!(TextureEntry::unpack(entry.pack()), entry);
        for bit in 0..2 {
            let all = [u32::MAX, u32::MAX];
            let one = TextureEntry::unpack(all);
            let words = one.pack();
            // Reserved bits (30, 31 of word 0) are dropped by a round trip.
            assert_eq!(words[1], all[1]);
            assert_eq!(words[0], all[0] & 0x3FFF_FFFF, "word {bit}");
        }
    }

    #[test]
    fn the_tiled_payload_round_trips_and_refuses_what_does_not_fit() {
        for (slot, base) in [(0, 0), (1, 1), (TILED_TABLE_SLOT_MAX, TILED_BASE_MAX), (77, 12345)] {
            let word = pack_tiled_word(slot, base).expect("fits");
            assert_eq!(unpack_tiled_word(word), (slot, base));
        }
        assert_eq!(pack_tiled_word(TILED_TABLE_SLOT_MAX + 1, 0), None);
        assert_eq!(pack_tiled_word(0, TILED_BASE_MAX + 1), None);
        assert_eq!(TILED_BASE_BITS + TILED_TABLE_SLOT_BITS, 32, "the two fields are the whole word");
    }

    #[test]
    fn sampler_classes_map_both_ways() {
        for class in 1..=5 {
            let anisotropy = anisotropy_of_sampler_class(class).unwrap();
            assert_eq!(sampler_class_for_anisotropy(anisotropy), class);
        }
        assert_eq!(anisotropy_of_sampler_class(0), None);
        assert_eq!(anisotropy_of_sampler_class(6), None);
        let expected = [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3), (7, 3), (8, 4), (15, 4), (16, 5), (1000, 5)];
        for (anisotropy, class) in expected {
            assert_eq!(sampler_class_for_anisotropy(anisotropy), class, "anisotropy {anisotropy}");
        }
    }

    #[test]
    fn wgsl_constants_carry_the_rust_numbers() {
        let wgsl = wgsl_constants();
        assert!(wgsl.contains(&format!("TEXTURE_HANDLE_ID_MASK: u32 = {HANDLE_ID_MASK}u")));
        assert!(wgsl.contains("TEXTURE_NONE_HANDLE: u32 = 4294967295u"));
        assert!(wgsl.contains(&format!("TEXTURE_ENTRY_PHYSICAL_MASK: u32 = {PHYSICAL_SLOT_MAX}u")));
    }
}
