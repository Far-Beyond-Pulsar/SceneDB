//! Fuzzes `cells::Mirror`: what a client does with the datagrams of a server, or of whoever says to be one.
//!
//! The input plays a small world and says what happens to each datagram on its way: it arrives as it is, bytes of
//! it are changed, it is cut off, or something else arrives in its place. Reading may refuse any of it, but must
//! never panic, read outside the datagram or write outside the record, whatever was read before.
#![no_main]

use libfuzzer_sys::fuzz_target;
use pulsar_scenedb::cells::{
    Audience, Budget, Fanout, Layout, Mirror, NetId, Number, Parcel, Publisher, Range, State, Value, Viewer,
};

const NEAR: Range = Range { enter: 60.0, exit: 70.0, max_objects: 1_000 };
const BUDGET: Budget = Budget { bytes_per_s: 1 << 30, burst: 1 << 20, datagram: 1150, overhead: 0 };

struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn byte(&mut self) -> u8 {
        let first = self.0.first().copied().unwrap_or(0);
        self.0 = self.0.get(1..).unwrap_or(&[]);
        first
    }
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let (taken, left) = self.0.split_at(n.min(self.0.len()));
        self.0 = left;
        taken
    }
}

fn read(mirror: &mut Mirror, datagram: &[u8], numbers: usize, bytes: usize) {
    let _ = mirror.read(
        datagram,
        |seen| {
            assert_eq!((seen.state.numbers.len(), seen.state.bytes.len()), (numbers, bytes));
            assert!(!seen.object.is_none() && seen.state.numbers.iter().all(|n| n.is_finite()));
        },
        |said| assert!(said.bytes.len() <= datagram.len()),
    );
}

fn arrive(input: &mut Input<'_>, datagram: &[u8]) -> Vec<u8> {
    let mut datagram = datagram.to_vec();
    match input.byte() % 5 {
        0 | 1 => {}
        2 => {
            for _ in 0..1 + input.byte() % 4 {
                let at = usize::from(input.byte()) << 2 | usize::from(input.byte() & 3);
                let len = datagram.len().max(1);
                if let Some(byte) = datagram.get_mut(at % len) {
                    *byte = input.byte();
                }
            }
        }
        3 => datagram.truncate(usize::from(input.byte()) << 2),
        _ => {
            let length = input.byte().into();
            datagram = input.bytes(length).to_vec();
        }
    }
    datagram
}

fuzz_target!(|data: &[u8]| {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        scenedb_impl::install_static();
        profiling::boundary::install(profiling_impl::profiling_impl_api());
    });
    let mut input = Input(data);
    // Records whose runs have a head of one byte, and records whose runs have one of two.
    let bytes = usize::from(input.byte());
    let bytes = if bytes < 128 { bytes % 16 } else { bytes };
    let bytes = bytes.min(256 - 14);
    let numbers = [Number::steps(0.01), Number::steps(0.01), Number::steps(0.01), Number::degrees(0.1)];
    let layout = Layout::new(50.0, &numbers, bytes, &[]);
    let (mut publisher, mut fanout) = (Publisher::new(&layout), Fanout::new(&layout, NEAR));
    let mut viewer = Viewer::new([0.0; 3], 0);
    let mut mirror = Mirror::new(&layout);
    let mut objects = vec![(None, [0.0f64; 4], vec![0u8; bytes]); 1 + usize::from(input.byte() % 40)];
    for tick in 1..=40u32 {
        if input.0.is_empty() {
            break;
        }
        let changes = 1 + input.byte() % 8;
        let mut said = Vec::new();
        for _ in 0..changes {
            let which = usize::from(input.byte()) % objects.len();
            let (place, at, plain) = &mut objects[which];
            let object = NetId::new(u16::from(which % 3 == 0), which as u64 + 1);
            let what = input.byte();
            match what % 4 {
                0 => at[usize::from(what >> 4) % 4] += f64::from(input.byte() as i8),
                1 if bytes > 0 => plain[usize::from(input.byte()) % bytes] = what,
                2 => {
                    let to = [Audience::Near, Audience::Everyone, Audience::Player(0)][usize::from(what >> 4) % 3];
                    let length = input.byte().into();
                    said.push(Value { object, field: 1, to, bytes: vec![what; length].into() });
                }
                _ => {
                    if let Some(place) = place.take() {
                        publisher.remove(place);
                        continue;
                    }
                }
            }
            publisher.set(object, place, State { numbers: at, bytes: plain });
        }
        fanout.begin(tick, [publisher.publish()], said, []);
        viewer.select(&fanout);
        fanout.encode();
        viewer.pack(&fanout, &BUDGET, usize::MAX, u64::from(tick) * 33_333, |parcel| match parcel {
            Parcel::Datagram(datagram) => read(&mut mirror, &arrive(&mut input, datagram), 4, bytes),
            Parcel::Values { tick, lasting, bytes } => {
                let _ = mirror.read_values(tick, lasting, &arrive(&mut input, bytes), |_| {});
            }
        });
        if let Some(ack) = mirror.ack() {
            viewer.acknowledge(ack, tick);
        }
        mirror.forget(tick, viewer.dropped());
        let _ = mirror.find(NetId::new(1, 1));
    }
});
