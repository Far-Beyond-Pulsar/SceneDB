//! A [`Layout`] worked out: where each number of a record is, and how a state becomes a record and back.

use super::diff;
use super::wire::{unzigzag, zigzag};
use super::{Cell, Layout, State, MAX_RECORD, MAX_SLOTS};

/// How far past its cell's edge an object goes before it changes cell, as a fraction of the cell: one that
/// walks along an edge stays put.
const STAY: i64 = 16;
/// Most bytes of a whole block in a datagram.
const BLOCK_BYTES: usize = 1000;
/// A block's own head at most: version, age, frame, cell, two masks.
const HEAD_BYTES: usize = 2 + 10 + 15 + 8;
/// Largest id on the wire.
const ID_BYTES: usize = 10;
/// Changed whenever datagrams are read in another way.
const FORMAT: u64 = 2;

/// Where a number is in a record.
#[derive(Clone, Copy, Debug)]
struct Kept {
    at: usize,
    step: f64,
    /// Values times this are steps.
    inverse: f64,
    /// Steps of a whole turn, 0 for a number that does not wrap. One that does has two bytes, others four.
    turn: i64,
}

#[derive(Clone, Debug)]
pub(super) struct Plan {
    numbers: Vec<Kept>,
    /// Where the plain bytes start, and how many there are.
    bytes_at: usize,
    bytes: usize,
    /// A record's bytes, and its share of a block: the same rounded up to whole words.
    pub size: usize,
    pub stride: usize,
    /// Objects in a segment.
    pub slots: usize,
    /// A cell's side in position steps.
    side: i64,
    /// What a record is taken to be before anything was received.
    pub rest: Vec<u8>,
}

fn steps(value: f64) -> i64 {
    // `f64::round` is a call on a processor without SSE4.1, and this runs for every number of every object.
    if value.is_finite() {
        (value + 0.5f64.copysign(value)) as i64
    } else {
        0
    }
}

fn clamp(steps: i64) -> i32 {
    steps.clamp(i32::MIN.into(), i32::MAX.into()) as i32
}

impl Plan {
    pub fn new(layout: &Layout) -> Self {
        let numbers = &layout.numbers;
        assert!(numbers.len() >= 3, "a layout starts with a position: three numbers");
        let step = numbers[0].step;
        assert!(
            numbers[..3].iter().all(|n| n.step == step && n.wrap.is_none()),
            "the numbers of the position have one step and do not wrap"
        );
        let positive = |v: f64| v.is_finite() && v > 0.0;
        assert!(positive(layout.cell_size) && numbers.iter().all(|n| positive(n.step)), "sizes and steps are positive");
        let mut at = 0;
        let kept = |number: &super::Number| {
            let turn = number.wrap.map_or(0, |wrap| steps(wrap / number.step));
            assert!((0..=1 << 16).contains(&turn) && (turn != 0 || number.wrap.is_none()), "a turn has 1 to 65,536 steps");
            let this = at;
            at += if turn == 0 { 4 } else { 2 };
            Kept { at: this, step: number.step, inverse: 1.0 / number.step, turn }
        };
        let mut numbers: Vec<Kept> = numbers.iter().map(kept).collect();
        // Side by side, the bytes that change with each step are one run of the diff: the lower halves of x and
        // z (what walks changes both), then of y, then the upper halves in the same order.
        for (lane, at) in [0, 4, 2].into_iter().enumerate() {
            numbers[lane].at = at;
        }
        let size = at + layout.bytes;
        assert!(size <= MAX_RECORD, "a record has at most {MAX_RECORD} bytes");
        let worst = diff::worst(size) + ID_BYTES;
        let mut plan = Self {
            numbers,
            bytes_at: at,
            bytes: layout.bytes,
            size,
            stride: size.next_multiple_of(8),
            slots: ((BLOCK_BYTES - HEAD_BYTES) / worst).clamp(1, MAX_SLOTS),
            side: steps(layout.cell_size / step).clamp(16, i64::from(i32::MAX / 4)),
            rest: vec![0; size.next_multiple_of(8)],
        };
        for lane in 3..plan.numbers.len() {
            let mut rest = std::mem::take(&mut plan.rest);
            plan.put(lane, layout.rest.get(lane).copied().unwrap_or(0.0), &mut rest);
            plan.rest = rest;
        }
        plan
    }

    pub fn fingerprint(&self, layout: &Layout) -> u64 {
        let numbers = self.numbers.iter().flat_map(|n| [n.step.to_bits(), n.turn as u64]);
        let whole = [FORMAT, self.side as u64, self.bytes as u64, self.slots as u64, layout.numbers.len() as u64];
        let rest = self.rest.iter().map(|&byte| u64::from(byte));
        whole.into_iter().chain(numbers).chain(rest).flat_map(u64::to_le_bytes).fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// A cell's side, as it is in steps.
    pub fn cell_size(&self) -> f64 {
        self.side as f64 * self.numbers[0].step
    }

    /// The furthest an object may be outside its cell.
    pub fn overhang(&self) -> f64 {
        self.cell_size() / STAY as f64
    }

    /// Number `lane`, which is none of the position's.
    fn put(&self, lane: usize, value: f64, record: &mut [u8]) {
        let kept = self.numbers[lane];
        let steps = steps(value * kept.inverse);
        if kept.turn == 0 {
            record[kept.at..kept.at + 4].copy_from_slice(&zigzag(clamp(steps)).to_le_bytes());
        } else {
            // Most are within the turn already, and a division costs more than all the rest.
            let steps = if (0..kept.turn).contains(&steps) { steps } else { steps.rem_euclid(kept.turn) };
            record[kept.at..kept.at + 2].copy_from_slice(&(steps as u16).to_le_bytes());
        }
    }

    /// The cell of an object, and its record. It stays in `home` while it is no further out than the overhang.
    pub fn place(&self, state: State<'_>, home: Option<Cell>, record: &mut [u8]) -> Cell {
        assert_eq!((state.numbers.len(), state.bytes.len()), (self.numbers.len(), self.bytes), "a state of the layout");
        let position: [i64; 3] = std::array::from_fn(|axis| steps(state.numbers[axis] * self.numbers[axis].inverse));
        let local = |cell: Cell, axis: usize| position[axis].saturating_sub(i64::from(cell.0[axis]) * self.side);
        let out = self.side / STAY;
        let stays = |home: &Cell| (0..3).all(|axis| (-out..self.side + out).contains(&local(*home, axis)));
        let cell = home.filter(stays).unwrap_or_else(|| Cell(position.map(|steps| clamp(steps.div_euclid(self.side)))));
        for axis in 0..3 {
            let at = self.numbers[axis].at;
            let steps = clamp(local(cell, axis).saturating_add(out)) as u32;
            record[at..at + 2].copy_from_slice(&(steps as u16).to_le_bytes());
            record[at + 6..at + 8].copy_from_slice(&((steps >> 16) as u16).to_le_bytes());
        }
        for lane in 3..self.numbers.len() {
            self.put(lane, state.numbers[lane], record);
        }
        record[self.bytes_at..self.size].copy_from_slice(state.bytes);
        cell
    }

    /// The numbers of a record in `cell`, and its plain bytes.
    pub fn state<'a>(&self, cell: Cell, record: &'a [u8], numbers: &'a mut Vec<f64>) -> State<'a> {
        numbers.clear();
        numbers.extend(self.numbers.iter().enumerate().map(|(lane, kept)| {
            let two = |at: usize| u32::from(u16::from_le_bytes([record[at], record[at + 1]]));
            let steps = if lane < 3 {
                let local = (two(kept.at) | two(kept.at + 6) << 16) as i32;
                i64::from(cell.0[lane]) * self.side - self.side / STAY + i64::from(local)
            } else if kept.turn == 0 {
                unzigzag(two(kept.at) | two(kept.at + 2) << 16).into()
            } else {
                two(kept.at).into()
            };
            steps as f64 * kept.step
        }));
        State { numbers, bytes: &record[self.bytes_at..self.size] }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Number;
    use super::*;

    fn layout() -> Layout {
        let mut numbers = vec![Number::steps(1.0 / 2048.0); 3];
        numbers.extend([Number::degrees(360.0 / 65536.0); 3]);
        numbers.extend([Number::steps(1.0 / 4096.0); 3]);
        Layout::new(50.0, &numbers, 5, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    }

    #[test]
    fn a_state_comes_back_within_a_step() {
        let plan = Plan::new(&layout());
        assert_eq!((plan.size, plan.stride), (35, 40));
        let mut record = plan.rest.clone();
        for numbers in [
            [1.0, -2.5, 3.25, 90.0, -45.0, 359.9999, 1.0, 2.5, -0.5],
            [1e6, -1e6, 0.0, 720.5, 0.0, 0.0, 0.0, 1.0, 1.0],
            [-0.0001, 49.9999, -50.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ] {
            let cell = plan.place(State { numbers: &numbers, bytes: &[1, 2, 3, 4, 5] }, None, &mut record);
            let mut out = Vec::new();
            let state = plan.state(cell, &record, &mut out);
            assert_eq!(state.bytes, [1, 2, 3, 4, 5]);
            for lane in 0..9 {
                let mut off = (state.numbers[lane] - numbers[lane]).abs();
                if (3..6).contains(&lane) {
                    off = off.rem_euclid(360.0).min(360.0 - off.rem_euclid(360.0));
                }
                assert!(off <= plan.numbers[lane].step, "{lane}: {} for {}", state.numbers[lane], numbers[lane]);
            }
        }
    }

    #[test]
    fn an_object_at_an_edge_stays_in_its_cell() {
        let plan = Plan::new(&layout());
        let mut record = plan.rest.clone();
        let mut cell = |x: f64, home| {
            let numbers = [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            plan.place(State { numbers: &numbers, bytes: &[0; 5] }, home, &mut record)
        };
        let home = cell(49.0, None);
        assert_eq!(home, Cell([0, 0, 0]));
        assert_eq!(cell(52.0, Some(home)), home);
        assert_eq!(cell(52.0, None), Cell([1, 0, 0]));
        assert_eq!(cell(54.0, Some(home)), Cell([1, 0, 0]));
        assert_eq!(cell(f64::NAN, None), Cell([0, 0, 0]));
        assert_eq!(cell(f64::INFINITY, None), Cell([0, 0, 0]));
    }

    #[test]
    fn a_block_of_any_layout_fits_a_datagram() {
        for bytes in 0..=MAX_RECORD - 12 {
            let layout = Layout::new(50.0, &[Number::steps(0.01); 3], bytes, &[]);
            let plan = Plan::new(&layout);
            assert!((1..=MAX_SLOTS).contains(&plan.slots));
            assert!(plan.slots * (diff::worst(plan.size) + ID_BYTES) + HEAD_BYTES <= BLOCK_BYTES);
        }
    }

    #[test]
    fn layouts_that_differ_have_other_fingerprints() {
        let one = layout();
        assert_eq!(one.fingerprint(), layout().fingerprint());
        let mut other = layout();
        other.numbers[4].step *= 2.0;
        assert_ne!(one.fingerprint(), other.fingerprint());
        let mut other = layout();
        other.rest[7] = 2.0;
        assert_ne!(one.fingerprint(), other.fingerprint());
        let mut other = layout();
        other.cell_size = 60.0;
        assert_ne!(one.fingerprint(), other.fingerprint());
    }
}
