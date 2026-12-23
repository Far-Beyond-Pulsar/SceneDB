//! Storage for tiled residency: a pool of pages and the page tables that say where each tile of
//! each tiled texture is.
//!
//! A tiled texture is not one GPU texture. Each of its mip levels is cut into 128 by 128 texel
//! tiles, and only the tiles a view touches are resident, each in one *page* of a shared pool
//! (a page is a tile and a 4 texel border of its neighbours, 136 by 136 texels: the border is
//! what lets the texture unit filter across a tile edge without leaving the page). Where a tile
//! is lives in the texture's *page table*, one word per tile, in a table every tiled texture of
//! the device shares. This module owns that storage and nothing that decides *which* tiles are
//! wanted (that is the policy of the texture's owner) or what a tile's texels are (that is the
//! texture's source).
//!
//! # Layout of a texture's tiles ([`TileLayout`])
//!
//! A texture of power-of-two sides, 4 texels or more on the smaller. Levels run from 0 to the
//! last level whose smaller side is still 4 texels (a block of the compressed formats). A level
//! whose larger side is over 64 texels has its own pages, one per tile (the tiles of a level of
//! 128 or less are one tile). The *tail*, the levels whose larger side is 64 or less, is packed
//! into one **micro page**, each level in its own bordered rectangle ([`micro_rect`]); it is the
//! one page a texture needs to be sampled at all, so it is pinned and never replaced: a missing
//! tile is read from its coarsest resident ancestor, ending there, and a texture is never white
//! while its tiles stream.
//!
//! A texture's block in the table, relative to its base (words):
//!
//! ```text
//! 0               header: log2 width | log2 height << 5 | last level << 10 | own levels << 15 | srgb << 20
//!                 (0 until the block is written: a reader treats it as "not ready")
//! 1               the micro page's entry
//! 2 .. 2+own      for each own level, the word where its grid of tiles starts
//! then            the grids, row by row; an entry is 0 (not resident) or page index + 1
//! ```
//!
//! # The pool and the table
//!
//! [`TilePool`] makes two textures: the **atlas** (one 2D texture holding the pages in a grid, in
//! the cook's own compressed format) and the **table texture** (`Rgba8Unorm`, one table word per
//! texel, so a shader reads it with `textureLoad`). Both are ordinary textures to a
//! [`TextureStore`](crate::gpu::TextureStore): registered in it they take one physical slot each,
//! and a tiled texture's id ([`TextureStore::register_tiled`](crate::gpu::TextureStore)) owns
//! none, so any number of textures cost two slots (the whole point on a device with eleven).
//!
//! Pages arrive through [`TilePool::request_page`] (bytes made by the caller) and are written to
//! the atlas by [`TilePool::advance`] under an upload budget; only then does the table entry
//! point at the page, so a reader never sees a page whose texels are not there. A page is replaced
//! least recently used first, and only once it has gone unrequested for the hold time
//! ([`TilePool::set_hold_ms`]), which is the hysteresis against a view that looks back and
//! forth. Pinned pages (micro pages) are never replaced.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::gpu::texture_entry::{TILED_BASE_MAX, TILED_BASE_UNIT};
use crate::gpu::UploadBudget;

/// Texels of a tile's side.
pub const TILE_CONTENT: u32 = 128;
/// Texels of border a page carries on each side of its tile.
pub const TILE_BORDER: u32 = 4;
/// Texels of a page's side.
pub const PAGE_TEXELS: u32 = TILE_CONTENT + 2 * TILE_BORDER;
/// The largest side of a level that lives in the micro page.
pub const MICRO_MAX_SIDE: u32 = 64;
/// The smallest side of a level a tiled texture stores (one block of a compressed format).
pub const MIN_LEVEL_SIDE: u32 = 4;
/// Words in a row of the table texture.
pub const TABLE_WIDTH: u32 = 2048;
/// Rows of the table texture at most (`TABLE_WIDTH * TABLE_MAX_ROWS` words: what a block base
/// of [`TILED_BASE_MAX`] units reaches).
pub const TABLE_MAX_ROWS: u32 = 2048;
/// The table word of a tile that is not resident.
pub const NO_PAGE: u32 = 0;

/// `u32` words of the tile request bitmap a feedback buffer carries where the tiled read is compiled in:
/// one bit per page-table word of the largest table ([`TABLE_WIDTH`] by [`TABLE_MAX_ROWS`]), 512 KB. A bit is
/// **clear** where the word's tile was wanted: the feedback buffer is reset to all ones (the demand words'
/// one reset value) and a read clears its bit with `atomicAnd`. [`requested_words`] reads it.
pub const TILE_REQUEST_WORDS: u32 = TABLE_WIDTH * TABLE_MAX_ROWS / 32;

const INITIAL_TABLE_ROWS: u32 = 8;

// ---------------------------------------------------------------------------
// The layout of one texture's tiles
// ---------------------------------------------------------------------------

/// The rectangle `(x, y, side)` of the micro page that holds the level whose larger side is
/// `longest` (64, 32, 16, 8 or 4), border included: the level's texels start 4 texels in.
/// 72 + 40 + 24 is one row of the page, the smaller levels are the next.
pub const fn micro_rect(longest: u32) -> Option<(u32, u32, u32)> {
    match longest {
        64 => Some((0, 0, 72)),
        32 => Some((72, 0, 40)),
        16 => Some((112, 0, 24)),
        8 => Some((0, 72, 16)),
        4 => Some((16, 72, 12)),
        _ => None,
    }
}

/// How one texture's mip levels are cut into tiles, and where their table words are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileLayout {
    pub width: u32,
    pub height: u32,
    /// The last level stored (its smaller side is [`MIN_LEVEL_SIDE`]).
    pub last_level: u32,
    /// Levels `0..own_levels` have tile grids; `own_levels..=last_level` are in the micro page.
    pub own_levels: u32,
    /// Per own level: tiles across, tiles down, the word its grid starts at (relative to the block).
    grids: Vec<(u32, u32, u32)>,
    /// Words the block takes.
    pub words: u32,
}

impl TileLayout {
    /// The layout of a texture of `width` by `height` texels, `None` where it cannot be tiled: a
    /// side that is not a power of two, or under [`MIN_LEVEL_SIDE`].
    pub fn new(width: u32, height: u32) -> Option<TileLayout> {
        if !width.is_power_of_two() || !height.is_power_of_two() || width < MIN_LEVEL_SIDE || height < MIN_LEVEL_SIDE {
            return None;
        }
        let last_level = width.min(height).trailing_zeros() - 2;
        let own_levels = (0..=last_level)
            .take_while(|&level| (width >> level).max(height >> level) > MICRO_MAX_SIDE)
            .count() as u32;
        let mut grids = Vec::with_capacity(own_levels as usize);
        let mut next = 2 + own_levels;
        for level in 0..own_levels {
            let tiles_x = ((width >> level) / TILE_CONTENT).max(1);
            let tiles_y = ((height >> level) / TILE_CONTENT).max(1);
            grids.push((tiles_x, tiles_y, next));
            next += tiles_x * tiles_y;
        }
        Some(TileLayout { width, height, last_level, own_levels, grids, words: next })
    }

    /// The size of `level` in texels.
    pub fn level_size(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }

    /// Tiles across and down of an own level.
    pub fn tiles(&self, level: u32) -> (u32, u32) {
        let (x, y, _) = self.grids[level as usize];
        (x, y)
    }

    /// The word (relative to the block) of the tile `(tx, ty)` of an own level.
    pub fn tile_word(&self, level: u32, tx: u32, ty: u32) -> u32 {
        let (tiles_x, tiles_y, start) = self.grids[level as usize];
        debug_assert!(tx < tiles_x && ty < tiles_y);
        start + ty * tiles_x + tx
    }

    /// The word of the micro page's entry (relative to the block).
    pub const fn micro_word(&self) -> u32 {
        1
    }

    /// Whether the texture has a micro page (a level that is not an own level).
    pub fn has_micro(&self) -> bool {
        self.own_levels <= self.last_level
    }

    /// Every own-level tile `(level, tx, ty)`.
    pub fn all_tiles(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        (0..self.own_levels).flat_map(move |level| {
            let (tiles_x, tiles_y) = self.tiles(level);
            (0..tiles_y).flat_map(move |ty| (0..tiles_x).map(move |tx| (level, tx, ty)))
        })
    }

    /// Own-level tiles in all.
    pub fn tile_count(&self) -> u32 {
        self.grids.iter().map(|(x, y, _)| x * y).sum()
    }

    /// The block's words that are not tile entries, to write when it is made: the header (word 0),
    /// the micro entry left 0 (word 1) and the grid offsets. Returned as `(relative word, value)`
    /// in order from word 1; the header is word 0 and written last by [`Self::header`] so a
    /// reader never sees a ready header over a half-written block.
    pub fn directory(&self) -> Vec<u32> {
        let mut words = vec![0u32; (2 + self.own_levels) as usize];
        for (level, &(_, _, start)) in self.grids.iter().enumerate() {
            words[2 + level] = start;
        }
        words
    }

    /// The header word of a texture sampled as sRGB (`srgb`) or not.
    pub fn header(&self, srgb: bool) -> u32 {
        self.width.trailing_zeros()
            | (self.height.trailing_zeros() << 5)
            | (self.last_level << 10)
            | (self.own_levels << 15)
            | (u32::from(srgb) << 20)
    }

    /// The own-level tile whose entry is the block's word `relative`: `(level, tx, ty)`, `None` for the header,
    /// the micro entry, the grid offsets or a word past the grids. The inverse of [`Self::tile_word`].
    pub fn locate(&self, relative: u32) -> Option<(u32, u32, u32)> {
        let level = self.grids.iter().rposition(|&(_, _, start)| start <= relative)?;
        let (tiles_x, tiles_y, start) = self.grids[level];
        let index = relative - start;
        (index < tiles_x * tiles_y).then(|| (level as u32, index % tiles_x, index / tiles_x))
    }

    /// The pure reference of what a reader does with a missing tile: the level at or above `level`
    /// (coarser) whose tile containing the position is resident, given `resident`, which says
    /// whether an own-level tile `(level, tx, ty)` is. Own levels past the last are the micro page:
    /// `None` means the micro page. The shader does exactly this walk.
    pub fn resolve(&self, level: u32, tx: u32, ty: u32, resident: impl Fn(u32, u32, u32) -> bool) -> Option<(u32, u32, u32)> {
        let (mut level, mut tx, mut ty) = (level.min(self.last_level), tx, ty);
        while level < self.own_levels {
            if resident(level, tx, ty) {
                return Some((level, tx, ty));
            }
            level += 1;
            tx >>= 1;
            ty >>= 1;
        }
        None
    }
}

/// The WGSL constants and the micro page's rectangle lookup of this layout, for the tiled read to
/// include instead of retyping the numbers (the materials' `scene_texture_tiled.wgsl`): the tile and
/// page sizes, the page table texture's row width as a shift and a mask, and
/// `scene_tiled_micro_origin(longest)`, [`micro_rect`] as a function.
pub fn wgsl_constants() -> String {
    let mut text = format!(
        "const SCENE_TILE_CONTENT: f32 = {TILE_CONTENT}.0;\n\
         const SCENE_TILE_BORDER: f32 = {TILE_BORDER}.0;\n\
         const SCENE_TILE_PAGE: f32 = {PAGE_TEXELS}.0;\n\
         const SCENE_TILE_TABLE_SHIFT: u32 = {}u;\n\
         const SCENE_TILE_TABLE_MASK: u32 = {}u;\n\
         const SCENE_TILE_REQUEST_WORDS: u32 = {TILE_REQUEST_WORDS}u;\n\
         fn scene_tiled_micro_origin(longest: u32) -> vec2<f32> {{\n",
        TABLE_WIDTH.trailing_zeros(),
        TABLE_WIDTH - 1,
    );
    // Largest first: a level of 64 or less is in the micro page, and `longest` is a power of two.
    let sides = [64u32, 32, 16, 8];
    for side in sides {
        let (x, y, _) = micro_rect(side).expect("a micro level");
        text.push_str(&format!("    if longest >= {side}u {{ return vec2<f32>({x}.0, {y}.0); }}\n"));
    }
    let (x, y, _) = micro_rect(MIN_LEVEL_SIDE).expect("the smallest micro level");
    text.push_str(&format!("    return vec2<f32>({x}.0, {y}.0);\n}}\n"));
    text
}

/// The page-table words a read-back tile request bitmap names: bit `b` of `region` (word `b / 32`, bit `b % 32`) is
/// clear where table word `b` was wanted ([`TILE_REQUEST_WORDS`]). `out` is cleared first and gets the words in
/// increasing order. O(words of `region`), and a word of ones is skipped at once.
pub fn requested_words(region: &[u32], out: &mut Vec<u32>) {
    out.clear();
    for (index, &word) in region.iter().enumerate() {
        let mut wanted = !word;
        while wanted != 0 {
            let bit = wanted.trailing_zeros();
            out.push(index as u32 * 32 + bit);
            wanted &= wanted - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Pure allocators
// ---------------------------------------------------------------------------

/// What a page allocation can fail with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageError {
    /// Every page is pinned, being written, or was requested within the hold time.
    Full,
}

#[derive(Clone, Copy, Debug)]
struct PageSlot {
    /// The table word the page belongs to (`None` for a free page).
    owner: Option<u32>,
    last_used: u64,
    pinned: bool,
    /// The texels have been written (a page being written is not replaceable).
    ready: bool,
}

/// The pool's pages: a free list and the least-recently-used order of the replaceable ones.
#[derive(Debug)]
pub struct PageAllocator {
    pages: Vec<PageSlot>,
    free: Vec<u32>,
    /// `(last_used, page)` of the pages that are resident, unpinned and ready.
    lru: BTreeSet<(u64, u32)>,
}

impl PageAllocator {
    pub fn new(capacity: u32) -> Self {
        Self {
            pages: vec![PageSlot { owner: None, last_used: 0, pinned: false, ready: false }; capacity as usize],
            free: (0..capacity).rev().collect(),
            lru: BTreeSet::new(),
        }
    }

    pub fn capacity(&self) -> u32 {
        self.pages.len() as u32
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    /// Pages in use (owned, ready or not).
    pub fn used(&self) -> u32 {
        self.capacity() - self.free_count()
    }

    pub fn pinned(&self) -> u32 {
        self.pages.iter().filter(|page| page.owner.is_some() && page.pinned).count() as u32
    }

    /// A page for the table word `owner`: a free one, else the least recently used unpinned page
    /// that was last used at or before `now - hold` (returned with the word it served, which loses
    /// its page). `Full` when none is.
    pub fn acquire(&mut self, owner: u32, pinned: bool, now: u64, hold: u64) -> Result<(u32, Option<u32>), PageError> {
        let (page, evicted) = if let Some(page) = self.free.pop() {
            (page, None)
        } else {
            let &(last_used, page) = self.lru.iter().next().ok_or(PageError::Full)?;
            if last_used.saturating_add(hold) > now {
                return Err(PageError::Full);
            }
            self.lru.remove(&(last_used, page));
            (page, self.pages[page as usize].owner)
        };
        self.pages[page as usize] = PageSlot { owner: Some(owner), last_used: now, pinned, ready: false };
        Ok((page, evicted))
    }

    /// The page's texels are written: it can now be replaced (unless pinned).
    pub fn ready(&mut self, page: u32) {
        let slot = &mut self.pages[page as usize];
        slot.ready = true;
        if !slot.pinned {
            self.lru.insert((slot.last_used, page));
        }
    }

    /// The page was used (requested) at `now`.
    pub fn touch(&mut self, page: u32, now: u64) {
        let slot = &mut self.pages[page as usize];
        if slot.owner.is_none() {
            return;
        }
        if slot.ready && !slot.pinned {
            self.lru.remove(&(slot.last_used, page));
            self.lru.insert((now, page));
        }
        slot.last_used = now.max(slot.last_used);
    }

    /// Gives the page back.
    pub fn release(&mut self, page: u32) {
        let slot = &mut self.pages[page as usize];
        if slot.owner.take().is_none() {
            return;
        }
        self.lru.remove(&(slot.last_used, page));
        slot.pinned = false;
        slot.ready = false;
        self.free.push(page);
    }

    pub fn owner(&self, page: u32) -> Option<u32> {
        self.pages[page as usize].owner
    }
}

/// The table's words, handed out in blocks of [`TILED_BASE_UNIT`] words: first fit, neighbours
/// merged on free.
#[derive(Debug)]
pub struct TableBlocks {
    /// Free runs, `start unit -> length in units`.
    free: BTreeMap<u32, u32>,
    units: u32,
}

impl TableBlocks {
    pub fn new(units: u32) -> Self {
        let mut free = BTreeMap::new();
        if units > 0 {
            free.insert(0, units);
        }
        Self { free, units }
    }

    pub fn units(&self) -> u32 {
        self.units
    }

    pub fn free_units(&self) -> u32 {
        self.free.values().sum()
    }

    /// Adds `extra` units at the end.
    pub fn grow(&mut self, extra: u32) {
        let at = self.units;
        self.units += extra;
        self.release(at, extra);
    }

    /// `units` contiguous units: the start of the first run that holds them.
    pub fn alloc(&mut self, units: u32) -> Option<u32> {
        let (&start, &length) = self.free.iter().find(|(_, &length)| length >= units)?;
        self.free.remove(&start);
        if length > units {
            self.free.insert(start + units, length - units);
        }
        Some(start)
    }

    /// Gives a run back.
    pub fn release(&mut self, start: u32, units: u32) {
        if units == 0 {
            return;
        }
        let (mut start, mut units) = (start, units);
        if let Some((&before, &length)) = self.free.range(..start).next_back() {
            if before + length == start {
                self.free.remove(&before);
                start = before;
                units += length;
            }
        }
        if let Some(&length) = self.free.get(&(start + units)) {
            self.free.remove(&(start + units));
            units += length;
        }
        self.free.insert(start, units);
    }
}

// ---------------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------------

/// What a pool is made with.
#[derive(Clone, Copy, Debug)]
pub struct TilePoolConfig {
    /// The pages' texel format (the format tiles are cooked in: `Bc7RgbaUnorm` or `Rgba8Unorm`).
    pub format: wgpu::TextureFormat,
    /// Bytes of page memory the pool may take (the atlas is the least square of pages that holds
    /// it, within the device's largest 2D texture).
    pub budget_bytes: u64,
    /// The device's `max_texture_dimension_2d`.
    pub max_texture_dimension: u32,
    /// How long, in the caller's milliseconds, a page nobody asked for stays ([`TilePool::set_hold_ms`]).
    pub hold_ms: u64,
}

/// Why the pool refused something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePoolError {
    /// The format is not one whose pages the pool can hold.
    UnsupportedFormat,
    /// The budget is under one page, or the device cannot make a texture of one page.
    TooSmall,
    /// The table has no room for a block (the table is at its largest).
    TableFull,
    /// No page can be given: all pinned, being written, or inside the hold time.
    PagesFull,
    /// The bytes are not one page of the pool's format.
    WrongPageSize,
}

/// What [`TilePool::request_page`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageRequest {
    /// A page is reserved and (from [`TilePool::request_page`]) the bytes are queued: the entry
    /// points at it once [`TilePool::advance`] has written them.
    Queued { replaced: bool },
    /// The tile is resident (its recency was refreshed).
    Resident,
    /// The tile already has a page: reserved, or its bytes queued.
    AlreadyQueued,
}

/// What one [`TilePool::advance`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolReport {
    pub pages_written: usize,
    pub bytes_written: usize,
    /// Pages still waiting for the budget.
    pub pages_pending: usize,
    pub table_bytes_written: usize,
}

/// Counters over the pool's life.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub pages_requested: u64,
    pub pages_written: u64,
    pub pages_replaced: u64,
    pub requests_refused: u64,
    pub table_growths: u64,
}

struct PendingPage {
    page: u32,
    word: u32,
    bytes: Vec<u8>,
}

/// The atlas, the table texture and their bookkeeping. One per device.
pub struct TilePool {
    device: Arc<wgpu::Device>,
    format: wgpu::TextureFormat,
    block_dim: u32,
    page_bytes: usize,
    pages_per_row: u32,
    atlas: wgpu::Texture,
    table: wgpu::Texture,
    rows: u32,
    /// The table's words, as the texture will hold them once flushed.
    shadow: Vec<u32>,
    /// Row -> the first and last dirty column.
    dirty: BTreeMap<u32, (u32, u32)>,
    table_generation: u64,
    blocks: TableBlocks,
    /// The end, in words, of the highest block ever handed out: what a feedback readback must cover.
    table_high_water: u32,
    pages: PageAllocator,
    pending: VecDeque<PendingPage>,
    /// Words with a page reserved or their bytes queued.
    queued: HashSet<u32>,
    /// Word -> the page reserved for it, until [`TilePool::fill_page`] gives its texels.
    reserved: HashMap<u32, u32>,
    hold_ms: u64,
    stats: PoolStats,
}

/// Bytes of one page of `format`, and the format's block side in texels; `None` for a format a
/// pool cannot hold.
pub fn page_geometry(format: wgpu::TextureFormat) -> Option<(usize, u32)> {
    match format {
        wgpu::TextureFormat::Bc7RgbaUnorm => Some((((PAGE_TEXELS / 4) * (PAGE_TEXELS / 4) * 16) as usize, 4)),
        wgpu::TextureFormat::Rgba8Unorm => Some(((PAGE_TEXELS * PAGE_TEXELS * 4) as usize, 1)),
        _ => None,
    }
}

impl TilePool {
    /// Pages the config's budget buys, within what one atlas can hold: the pool's capacity.
    pub fn planned_pages(config: &TilePoolConfig) -> Result<(u32, u32), TilePoolError> {
        let (page_bytes, _) = page_geometry(config.format).ok_or(TilePoolError::UnsupportedFormat)?;
        let per_side_max = config.max_texture_dimension / PAGE_TEXELS;
        let wanted = (config.budget_bytes / page_bytes as u64).min(u64::from(per_side_max) * u64::from(per_side_max));
        if wanted == 0 {
            return Err(TilePoolError::TooSmall);
        }
        // The least square that holds them: pages across.
        let across = ((wanted as f64).sqrt().ceil() as u32).clamp(1, per_side_max);
        Ok((across, (wanted as u32).min(across * across)))
    }

    pub fn new(device: Arc<wgpu::Device>, config: TilePoolConfig) -> Result<TilePool, TilePoolError> {
        let (page_bytes, block_dim) = page_geometry(config.format).ok_or(TilePoolError::UnsupportedFormat)?;
        let (across, capacity) = Self::planned_pages(&config)?;
        let side = across * PAGE_TEXELS;
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tile pool atlas"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: config.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let table = Self::make_table(&device, INITIAL_TABLE_ROWS);
        let words = (INITIAL_TABLE_ROWS * TABLE_WIDTH) as usize;
        Ok(TilePool {
            device,
            format: config.format,
            block_dim,
            page_bytes,
            pages_per_row: across,
            atlas,
            table,
            rows: INITIAL_TABLE_ROWS,
            shadow: vec![0; words],
            dirty: BTreeMap::new(),
            table_generation: 0,
            blocks: TableBlocks::new(words as u32 / TILED_BASE_UNIT),
            table_high_water: 0,
            pages: PageAllocator::new(capacity),
            pending: VecDeque::new(),
            queued: HashSet::new(),
            reserved: HashMap::new(),
            hold_ms: config.hold_ms,
            stats: PoolStats::default(),
        })
    }

    fn make_table(device: &wgpu::Device, rows: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tile pool page table"),
            size: wgpu::Extent3d { width: TABLE_WIDTH, height: rows, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// The format's block side in texels (4 for BC7, 1 for RGBA8).
    pub fn block_dim(&self) -> u32 {
        self.block_dim
    }

    /// Bytes of one page.
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn capacity(&self) -> u32 {
        self.pages.capacity()
    }

    pub fn pages_per_row(&self) -> u32 {
        self.pages_per_row
    }

    pub fn atlas(&self) -> &wgpu::Texture {
        &self.atlas
    }

    /// The page-table texture. It is replaced by a larger one when the table grows: compare
    /// [`Self::table_generation`] and re-register it where it is bound.
    pub fn table_texture(&self) -> &wgpu::Texture {
        &self.table
    }

    /// Moves when [`Self::table_texture`] is a different texture.
    pub fn table_generation(&self) -> u64 {
        self.table_generation
    }

    /// Bytes the atlas and the table take.
    pub fn video_bytes(&self) -> u64 {
        let side = u64::from(self.pages_per_row * PAGE_TEXELS);
        let atlas = match self.block_dim {
            4 => side * side,
            _ => side * side * 4,
        };
        atlas + u64::from(TABLE_WIDTH) * u64::from(self.rows) * 4
    }

    pub fn set_hold_ms(&mut self, hold_ms: u64) {
        self.hold_ms = hold_ms;
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    pub fn pages_used(&self) -> u32 {
        self.pages.used()
    }

    pub fn pages_pinned(&self) -> u32 {
        self.pages.pinned()
    }

    pub fn pages_pending(&self) -> usize {
        self.pending.len()
    }

    /// The end, in words, of the highest block ever given out (never goes down): the part of the table a tile
    /// request bitmap needs to cover.
    pub fn table_words_high_water(&self) -> u32 {
        self.table_high_water
    }

    pub fn table_words_free(&self) -> u32 {
        self.blocks.free_units() * TILED_BASE_UNIT
    }

    /// Where page `page` is in the atlas, in texels.
    pub fn page_origin(&self, page: u32) -> (u32, u32) {
        ((page % self.pages_per_row) * PAGE_TEXELS, (page / self.pages_per_row) * PAGE_TEXELS)
    }

    // ----- the table ------------------------------------------------------

    /// A block of `words` table words (cleared), for a texture's page table. Returns its base in
    /// [`TILED_BASE_UNIT`]s. The table grows (a new texture, [`Self::table_generation`] moves)
    /// when it is full, up to [`TABLE_MAX_ROWS`] rows.
    pub fn alloc_block(&mut self, words: u32) -> Result<u32, TilePoolError> {
        let units = words.div_ceil(TILED_BASE_UNIT);
        loop {
            if let Some(base) = self.blocks.alloc(units) {
                debug_assert!(base <= TILED_BASE_MAX);
                let first = (base * TILED_BASE_UNIT) as usize;
                for word in first..first + (units * TILED_BASE_UNIT) as usize {
                    self.shadow[word] = 0;
                }
                self.mark_dirty(base * TILED_BASE_UNIT, units * TILED_BASE_UNIT);
                self.table_high_water = self.table_high_water.max((base + units) * TILED_BASE_UNIT);
                return Ok(base);
            }
            if !self.grow_table() {
                return Err(TilePoolError::TableFull);
            }
        }
    }

    fn grow_table(&mut self) -> bool {
        if self.rows >= TABLE_MAX_ROWS {
            return false;
        }
        let rows = (self.rows * 2).min(TABLE_MAX_ROWS);
        let extra_units = (rows - self.rows) * TABLE_WIDTH / TILED_BASE_UNIT;
        self.table = Self::make_table(&self.device, rows);
        self.rows = rows;
        self.shadow.resize((rows * TABLE_WIDTH) as usize, 0);
        self.blocks.grow(extra_units);
        // The new texture is empty: every row is written again.
        for row in 0..rows {
            self.dirty.insert(row, (0, TABLE_WIDTH - 1));
        }
        self.table_generation += 1;
        self.stats.table_growths += 1;
        true
    }

    /// Gives a block back: the pages of its tiles are freed and its words cleared.
    pub fn free_block(&mut self, base_units: u32, words: u32) {
        let units = words.div_ceil(TILED_BASE_UNIT);
        let first = base_units * TILED_BASE_UNIT;
        let last = first + units * TILED_BASE_UNIT;
        for word in first..last {
            let value = self.shadow[word as usize];
            if value != NO_PAGE {
                self.pages.release(value - 1);
                self.shadow[word as usize] = 0;
            }
        }
        // Pages queued for words of the block are not written.
        let (mut keep, mut dropped) = (VecDeque::new(), Vec::new());
        for pending in self.pending.drain(..) {
            if (first..last).contains(&pending.word) {
                dropped.push(pending);
            } else {
                keep.push_back(pending);
            }
        }
        self.pending = keep;
        for pending in dropped {
            self.queued.remove(&pending.word);
            self.pages.release(pending.page);
        }
        // Nor are the pages reserved for them.
        let reserved: Vec<u32> = self.reserved.keys().copied().filter(|word| (first..last).contains(word)).collect();
        for word in reserved {
            self.cancel_reservation(word);
        }
        self.mark_dirty(first, last - first);
        self.blocks.release(base_units, units);
    }

    /// Writes table words directly (a header, the grid offsets): visible once flushed.
    pub fn write_words(&mut self, word: u32, values: &[u32]) {
        for (index, &value) in values.iter().enumerate() {
            self.shadow[word as usize + index] = value;
        }
        self.mark_dirty(word, values.len() as u32);
    }

    /// The table word's value now (as the texture will hold it once flushed).
    pub fn word(&self, word: u32) -> u32 {
        self.shadow[word as usize]
    }

    fn mark_dirty(&mut self, word: u32, count: u32) {
        let mut word = word;
        let end = word + count;
        while word < end {
            let (row, column) = (word / TABLE_WIDTH, word % TABLE_WIDTH);
            let run = (end - word).min(TABLE_WIDTH - column);
            let entry = self.dirty.entry(row).or_insert((column, column + run - 1));
            entry.0 = entry.0.min(column);
            entry.1 = entry.1.max(column + run - 1);
            word += run;
        }
    }

    // ----- the pages ------------------------------------------------------

    /// The page the table word holds a tile in, once it is written.
    pub fn page_of(&self, word: u32) -> Option<u32> {
        match self.shadow[word as usize] {
            NO_PAGE => None,
            value => Some(value - 1),
        }
    }

    pub fn is_queued(&self, word: u32) -> bool {
        self.queued.contains(&word)
    }

    /// A page for the tile whose table word is `word`, with `bytes` its texels
    /// (`page_bytes` of them, in the layout [`Self::page_layout`] gives). `pinned` pages are never
    /// replaced. A tile that is resident or queued is not made again (a resident one is refreshed).
    pub fn request_page(&mut self, word: u32, bytes: Vec<u8>, pinned: bool, now_ms: u64) -> Result<PageRequest, TilePoolError> {
        if self.page_of(word).is_none() && !self.queued.contains(&word) && bytes.len() != self.page_bytes {
            return Err(TilePoolError::WrongPageSize);
        }
        let request = self.reserve_page(word, pinned, now_ms)?;
        if let PageRequest::Queued { .. } = request {
            self.fill_page(word, bytes)?;
        }
        Ok(request)
    }

    /// A page for the tile whose table word is `word` before its texels are at hand (they are read
    /// elsewhere); [`Self::fill_page`] gives them. Until then the page is not replaceable and the
    /// entry does not point at it. A replaced tile's entry is cleared now.
    pub fn reserve_page(&mut self, word: u32, pinned: bool, now_ms: u64) -> Result<PageRequest, TilePoolError> {
        if let Some(page) = self.page_of(word) {
            self.pages.touch(page, now_ms);
            return Ok(PageRequest::Resident);
        }
        if self.queued.contains(&word) {
            return Ok(PageRequest::AlreadyQueued);
        }
        self.stats.pages_requested += 1;
        match self.pages.acquire(word, pinned, now_ms, self.hold_ms) {
            Ok((page, evicted)) => {
                if let Some(owner) = evicted {
                    // The old tile reads its parent from now on.
                    self.shadow[owner as usize] = NO_PAGE;
                    self.mark_dirty(owner, 1);
                    self.stats.pages_replaced += 1;
                }
                self.queued.insert(word);
                self.reserved.insert(word, page);
                Ok(PageRequest::Queued { replaced: evicted.is_some() })
            }
            Err(PageError::Full) => {
                self.stats.requests_refused += 1;
                Err(TilePoolError::PagesFull)
            }
        }
    }

    /// The texels of the page reserved for `word` ([`Self::reserve_page`]), queued for
    /// [`Self::advance`]. `false` when there is no reservation (its block was freed): the bytes
    /// are dropped.
    pub fn fill_page(&mut self, word: u32, bytes: Vec<u8>) -> Result<bool, TilePoolError> {
        if bytes.len() != self.page_bytes {
            return Err(TilePoolError::WrongPageSize);
        }
        let Some(page) = self.reserved.remove(&word) else {
            return Ok(false);
        };
        self.pending.push_back(PendingPage { page, word, bytes });
        Ok(true)
    }

    /// Gives back a page reserved for `word` whose texels will not come.
    pub fn cancel_reservation(&mut self, word: u32) {
        if let Some(page) = self.reserved.remove(&word) {
            self.queued.remove(&word);
            self.pages.release(page);
        }
    }

    /// Refreshes the recency of the tile's page (a view still wants it).
    pub fn touch(&mut self, word: u32, now_ms: u64) {
        if let Some(page) = self.page_of(word) {
            self.pages.touch(page, now_ms);
        }
    }

    /// The byte layout of one page: rows of blocks, `PAGE_TEXELS / block_dim` blocks a row.
    pub fn page_layout(&self) -> (u32, u32) {
        let blocks = PAGE_TEXELS / self.block_dim;
        (blocks, blocks)
    }

    /// Writes the pages that fit `budget` (in queue order, at least one, as an upload budget
    /// always does) and flushes the table: an entry points at a page only once its texels are
    /// written, and a replaced tile's entry is already clear.
    pub fn advance(&mut self, queue: &wgpu::Queue, budget: UploadBudget) -> PoolReport {
        let started = std::time::Instant::now();
        let mut report = PoolReport::default();
        while let Some(front) = self.pending.front() {
            if report.pages_written > 0
                && (report.bytes_written + front.bytes.len() > budget.bytes
                    || budget.time.is_some_and(|limit| started.elapsed() >= limit))
            {
                break;
            }
            let PendingPage { page, word, bytes } = self.pending.pop_front().expect("front exists");
            self.queued.remove(&word);
            let (x, y) = self.page_origin(page);
            let (blocks_x, blocks_y) = self.page_layout();
            let block_bytes = self.page_bytes / (blocks_x * blocks_y) as usize;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.atlas,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(blocks_x * block_bytes as u32),
                    rows_per_image: Some(blocks_y),
                },
                wgpu::Extent3d { width: PAGE_TEXELS, height: PAGE_TEXELS, depth_or_array_layers: 1 },
            );
            report.pages_written += 1;
            report.bytes_written += bytes.len();
            self.stats.pages_written += 1;
            // The word may have been freed with its block while queued (free_block drops those),
            // so a page that is still pending here is wanted.
            self.shadow[word as usize] = page + 1;
            self.mark_dirty(word, 1);
            self.pages.ready(page);
        }
        report.pages_pending = self.pending.len();
        report.table_bytes_written = self.flush_table(queue);
        report
    }

    /// Writes the table's changed spans to its texture; the bytes written.
    pub fn flush_table(&mut self, queue: &wgpu::Queue) -> usize {
        let mut written = 0;
        for (row, (first, last)) in std::mem::take(&mut self.dirty) {
            if row >= self.rows {
                continue;
            }
            let count = (last - first + 1) as usize;
            let start = (row * TABLE_WIDTH + first) as usize;
            let bytes: Vec<u8> = self.shadow[start..start + count].iter().flat_map(|word| word.to_le_bytes()).collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.table,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: first, y: row, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes.len() as u32), rows_per_image: Some(1) },
                wgpu::Extent3d { width: count as u32, height: 1, depth_or_array_layers: 1 },
            );
            written += bytes.len();
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_of_a_square_texture() {
        let layout = TileLayout::new(4096, 4096).unwrap();
        assert_eq!(layout.last_level, 10, "4096 down to 4 texels");
        assert_eq!(layout.own_levels, 6, "4096, 2048, 1024, 512, 256, 128 have pages; 64 and under are the micro page");
        assert_eq!(layout.tiles(0), (32, 32));
        assert_eq!(layout.tiles(5), (1, 1));
        assert_eq!(layout.tile_count(), 1024 + 256 + 64 + 16 + 4 + 1);
        assert!(layout.has_micro());
        // Directory 2 + own words, then the grids in order.
        assert_eq!(layout.tile_word(0, 0, 0), 2 + 6);
        assert_eq!(layout.tile_word(0, 31, 31), 2 + 6 + 1023);
        assert_eq!(layout.tile_word(1, 0, 0), 2 + 6 + 1024);
        assert_eq!(layout.words, 8 + 1365);
    }

    #[test]
    fn locate_is_the_inverse_of_tile_word_for_every_tile_and_names_nothing_else() {
        for (w, h) in [(4096, 4096), (1024, 256), (512, 4096), (256, 4), (64, 64)] {
            let layout = TileLayout::new(w, h).unwrap();
            for (level, tx, ty) in layout.all_tiles() {
                assert_eq!(layout.locate(layout.tile_word(level, tx, ty)), Some((level, tx, ty)), "{w}x{h}");
            }
            for relative in 0..(2 + layout.own_levels).min(layout.words) {
                assert_eq!(layout.locate(relative), None, "{w}x{h}: word {relative} is not a tile");
            }
            assert_eq!(layout.locate(layout.words), None, "{w}x{h}: past the grids");
            assert_eq!(layout.locate(u32::MAX), None);
        }
    }

    #[test]
    fn a_request_bitmap_names_the_words_whose_bits_are_clear_in_order() {
        let mut region = vec![u32::MAX; 4];
        let mut out = vec![99];
        requested_words(&region, &mut out);
        assert!(out.is_empty(), "an untouched (all ones) bitmap wants nothing");
        region[0] &= !(1 << 0);
        region[0] &= !(1 << 31);
        region[2] &= !(1 << 5);
        region[3] = 0;
        requested_words(&region, &mut out);
        let mut expected = vec![0, 31, 69];
        expected.extend(96..128);
        assert_eq!(out, expected);
        assert_eq!(TILE_REQUEST_WORDS * 32, TABLE_WIDTH * TABLE_MAX_ROWS, "a bit for every word of the largest table");
        assert!(wgsl_constants().contains(&format!("SCENE_TILE_REQUEST_WORDS: u32 = {TILE_REQUEST_WORDS}u")));
    }

    #[test]
    fn layout_of_rectangular_and_tiny_textures() {
        let wide = TileLayout::new(1024, 4).unwrap();
        assert_eq!((wide.last_level, wide.own_levels), (0, 1), "the smaller side is 4: one level");
        assert_eq!(wide.tiles(0), (8, 1));
        assert!(!wide.has_micro());
        let small = TileLayout::new(64, 64).unwrap();
        assert_eq!(small.own_levels, 0, "all in the micro page");
        assert_eq!(small.last_level, 4);
        assert_eq!(small.words, 2);
        assert!(small.has_micro());
        let four = TileLayout::new(4, 4).unwrap();
        assert_eq!((four.last_level, four.own_levels), (0, 0));
        for (w, h) in [(0, 8), (100, 64), (64, 3), (2, 2), (4096, 6)] {
            assert!(TileLayout::new(w, h).is_none(), "{w}x{h}");
        }
        let odd = TileLayout::new(256, 128).unwrap();
        assert_eq!(odd.tiles(0), (2, 1));
        assert_eq!(odd.tiles(1), (1, 1));
        assert_eq!(odd.level_size(2), (64, 32));
        assert_eq!(odd.own_levels, 2, "256x128 and 128x64 have pages, 64x32 is micro");
    }

    #[test]
    fn the_micro_rects_tile_one_page_without_overlap() {
        let mut taken = vec![false; (PAGE_TEXELS * PAGE_TEXELS) as usize];
        for side in [64, 32, 16, 8, 4] {
            let (x, y, size) = micro_rect(side).unwrap();
            assert_eq!(size, side + 2 * TILE_BORDER);
            assert!(x + size <= PAGE_TEXELS && y + size <= PAGE_TEXELS, "{side}");
            assert!(x % 4 == 0 && y % 4 == 0 && size % 4 == 0, "block aligned: {side}");
            for yy in y..y + size {
                for xx in x..x + size {
                    let cell = &mut taken[(yy * PAGE_TEXELS + xx) as usize];
                    assert!(!*cell, "{side} overlaps at {xx},{yy}");
                    *cell = true;
                }
            }
        }
        assert_eq!(micro_rect(128), None);
        assert_eq!(micro_rect(2), None);
    }

    #[test]
    fn a_missing_tile_reads_its_coarsest_resident_ancestor_and_ends_at_the_micro_page() {
        let layout = TileLayout::new(8192, 8192).unwrap();
        assert_eq!(layout.own_levels, 7);
        // Nothing resident: every position resolves to the micro page, never to nothing.
        for (level, tx, ty) in [(0, 63, 0), (0, 5, 40), (3, 7, 7), (6, 0, 0)] {
            assert_eq!(layout.resolve(level, tx, ty, |_, _, _| false), None);
        }
        // Level 2's tile holds position (level 0, tile 13, 6) -> (2, 3, 1).
        let resident = |level, tx, ty| (level, tx, ty) == (2, 3, 1);
        assert_eq!(layout.resolve(0, 13, 6, resident), Some((2, 3, 1)));
        // The finest resident one wins.
        let two = |level, tx, ty| matches!((level, tx, ty), (1, 6, 3) | (2, 3, 1));
        assert_eq!(layout.resolve(0, 13, 6, two), Some((1, 6, 3)));
        assert_eq!(layout.resolve(0, 13, 6, |l, x, y| (l, x, y) == (0, 13, 6)), Some((0, 13, 6)));
    }

    #[test]
    fn the_page_allocator_replaces_the_least_recently_used_after_the_hold_and_never_a_pinned_page() {
        let mut pages = PageAllocator::new(3);
        let (a, _) = pages.acquire(10, false, 0, 100).unwrap();
        let (b, _) = pages.acquire(11, false, 10, 100).unwrap();
        let (c, _) = pages.acquire(12, true, 20, 100).unwrap();
        for page in [a, b, c] {
            pages.ready(page);
        }
        assert_eq!(pages.free_count(), 0);
        assert_eq!(pages.pinned(), 1);
        // Inside the hold nothing may go.
        assert_eq!(pages.acquire(13, false, 50, 100), Err(PageError::Full));
        // Past it, the least recently used goes: a (last used 0).
        let (d, evicted) = pages.acquire(13, false, 105, 100).unwrap();
        assert_eq!((d, evicted), (a, Some(10)));
        pages.ready(d);
        // A touch moves b ahead of d's slot in the order: b was used at 10, d at 105; touch b at 200.
        pages.touch(b, 200);
        let (e, evicted) = pages.acquire(14, false, 310, 100).unwrap();
        assert_eq!((e, evicted), (d, Some(13)), "d (105) is older than b (200)");
        // The pinned page is never replaced, however old.
        pages.ready(e);
        let (f, evicted) = pages.acquire(15, false, 10_000, 0).unwrap();
        assert!(f == b || f == e);
        assert!(evicted.is_some());
        assert_ne!(f, c);
        assert_eq!(pages.owner(c), Some(12));
        // A page being written (not ready) is not replaceable either.
        let mut pages = PageAllocator::new(1);
        pages.acquire(1, false, 0, 0).unwrap();
        assert_eq!(pages.acquire(2, false, 1_000, 0), Err(PageError::Full));
        pages.release(0);
        assert!(pages.acquire(2, false, 1_000, 0).is_ok());
    }

    #[test]
    fn table_blocks_are_disjoint_and_merge_when_freed() {
        let mut blocks = TableBlocks::new(100);
        let a = blocks.alloc(30).unwrap();
        let b = blocks.alloc(30).unwrap();
        let c = blocks.alloc(30).unwrap();
        assert_eq!((a, b, c), (0, 30, 60));
        assert_eq!(blocks.alloc(11), None, "only 10 left");
        blocks.release(b, 30);
        blocks.release(a, 30);
        assert_eq!(blocks.alloc(60), Some(0), "the two freed neighbours are one run");
        blocks.release(0, 60);
        blocks.release(c, 30);
        assert_eq!(blocks.free_units(), 100);
        assert_eq!(blocks.alloc(100), Some(0));
        blocks.release(0, 100);
        blocks.grow(50);
        assert_eq!(blocks.alloc(150), Some(0), "the new units join the free run before them");
    }

    /// A seeded random sequence of allocations, frees, requests and touches against a model:
    /// no page is owned by two words, no live words overlap, and a free returns everything.
    #[test]
    fn a_long_random_sequence_keeps_the_allocators_consistent() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut pages = PageAllocator::new(16);
        let mut owner_of: std::collections::HashMap<u32, u32> = Default::default();
        let mut now = 0u64;
        for step in 0..4000u32 {
            now += next() % 7;
            let word = (next() % 64) as u32;
            match next() % 4 {
                0 | 1 => {
                    if owner_of.values().any(|&owner| owner == word) {
                        continue;
                    }
                    if let Ok((page, evicted)) = pages.acquire(word, next() % 11 == 0, now, 5) {
                        if let Some(old) = evicted {
                            owner_of.retain(|_, owner| *owner != old);
                        }
                        assert!(owner_of.insert(page, word).is_none(), "step {step}: page {page} given out twice");
                        pages.ready(page);
                    }
                }
                2 => {
                    if let Some((&page, _)) = owner_of.iter().find(|(_, &owner)| owner == word) {
                        pages.touch(page, now);
                    }
                }
                _ => {
                    if let Some((&page, _)) = owner_of.iter().find(|(_, &owner)| owner == word) {
                        pages.release(page);
                        owner_of.remove(&page);
                    }
                }
            }
            assert_eq!(pages.used() as usize, owner_of.len(), "step {step}");
            for (&page, &word) in &owner_of {
                assert_eq!(pages.owner(page), Some(word), "step {step}");
            }
        }
    }


    #[test]
    fn the_wgsl_constants_carry_the_rust_layout() {
        let wgsl = wgsl_constants();
        assert!(wgsl.contains("const SCENE_TILE_PAGE: f32 = 136.0;"));
        assert!(wgsl.contains("const SCENE_TILE_TABLE_SHIFT: u32 = 11u;") && wgsl.contains("const SCENE_TILE_TABLE_MASK: u32 = 2047u;"));
        // Every micro level's rectangle origin is in the lookup, and the smallest is the fall-through.
        for side in [64u32, 32, 16, 8, 4] {
            let (x, y, _) = micro_rect(side).unwrap();
            assert!(wgsl.contains(&format!("vec2<f32>({x}.0, {y}.0)")), "{side}");
        }
    }

    #[test]
    fn planned_pages_follow_the_budget_and_the_device_limit() {
        let config = |budget: u64, max: u32| TilePoolConfig {
            format: wgpu::TextureFormat::Bc7RgbaUnorm,
            budget_bytes: budget,
            max_texture_dimension: max,
            hold_ms: 0,
        };
        // 64 MB of 18 496 byte pages is 3 628, one atlas of 61 pages across (3 721 slots): 3 628 pages.
        let (across, pages) = TilePool::planned_pages(&config(64 << 20, 16384)).unwrap();
        assert_eq!(pages, (64u64 << 20) as u32 / 18_496);
        assert_eq!(across, 61);
        // A baseline device's 8192 side holds 60 across: 3 600 pages, whatever the budget.
        let (across, pages) = TilePool::planned_pages(&config(1 << 30, 8192)).unwrap();
        assert_eq!((across, pages), (60, 3600));
        assert_eq!(TilePool::planned_pages(&config(1000, 8192)), Err(TilePoolError::TooSmall));
        assert_eq!(
            TilePool::planned_pages(&TilePoolConfig { format: wgpu::TextureFormat::Bc5RgUnorm, ..config(1 << 20, 8192) }),
            Err(TilePoolError::UnsupportedFormat)
        );
        assert_eq!(page_geometry(wgpu::TextureFormat::Bc7RgbaUnorm), Some((18_496, 4)));
        assert_eq!(page_geometry(wgpu::TextureFormat::Rgba8Unorm), Some((73_984, 1)));
    }
}
