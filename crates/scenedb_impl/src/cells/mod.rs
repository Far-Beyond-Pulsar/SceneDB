//! The implementation of [`pulsar_scenedb::cells`]; its module docs say how the parts work together.

#[allow(unused_imports)]
pub use pulsar_scenedb::cells::*;

mod block;
mod diff;
mod fanout;
mod frames;
mod mirror;
mod plan;
mod publisher;
mod values;
mod viewer;
mod wire;
pub mod world;

/// In a datagram, the diff of a segment's block goes by the segment's number, and its values by that plus this.
const VALUES: u32 = MAX_SEGMENTS as u32;
/// The values every player gets, and those only this one does.
const SHARED: u32 = 2 * VALUES;
const OWN: u32 = SHARED + 1;

fn make_layout(cell_size: f64, numbers: &[Number], bytes: usize, rest: &[f64]) -> Layout {
    let layout = Layout { numbers: numbers.to_vec(), bytes, cell_size, rest: rest.to_vec() };
    // Refuses what cannot be.
    plan::Plan::new(&layout);
    layout
}

fn fingerprint_of(layout: &Layout) -> u64 {
    plan::Plan::new(layout).fingerprint(layout)
}

fn slots_of(layout: &Layout) -> usize {
    plan::Plan::new(layout).slots
}

fn make_publisher(layout: &Layout) -> Box<dyn PublisherOps> {
    Box::new(publisher::PublisherState::new(plan::Plan::new(layout)))
}

fn make_fanout(layout: &Layout, range: Range) -> Box<dyn FanoutOps> {
    Box::new(fanout::FanoutState::new(plan::Plan::new(layout), range))
}

fn make_viewer(position: [f64; 3], id: u32) -> Box<dyn ViewerOps> {
    Box::new(viewer::ViewerState::new(position, id))
}

fn make_mirror(layout: &Layout) -> Box<dyn MirrorOps> {
    Box::new(mirror::MirrorState::new(plan::Plan::new(layout)))
}

pub(crate) const API_CELLS_FREE: CellsFreeFns = CellsFreeFns {
    new_layout: make_layout,
    layout_fingerprint: fingerprint_of,
    layout_slots: slots_of,
    new_publisher: make_publisher,
    new_fanout: make_fanout,
    new_viewer: make_viewer,
    new_mirror: make_mirror,
};
