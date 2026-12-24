//! Cost of replication by cells: time per send, bytes per player and memory.
//! Objects walk at up to 5 m/s, every player sees about 100 of them, 5% of
//! the datagrams are lost and acknowledgements take 3 ticks. No sockets and
//! no encryption.
//!
//! `cargo bench -p scenedb_api --bench cells [-- players objects in_sight]`

use std::collections::VecDeque;
use std::time::Instant;

use scenedb_api::cells::{
    Ack, Budget, EncodePart, Fanout, Layout, Mirror, NetId, Number, Parcel, Place, Publisher, Range, State, Viewer,
};
use rayon::prelude::*;

const WARM: u32 = 60;
const TICKS: u32 = 150;
const RADIUS: f64 = 150.0;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct Player {
    viewer: Viewer,
    rng: Rng,
    number: u32,
    received: u64,
    acks: VecDeque<Ack>,
    bytes: usize,
    datagrams: usize,
}

fn layout() -> Layout {
    let (place, turn, size) = (Number::steps(0.002), Number::degrees(360.0 / 65_536.0), Number::steps(1.0 / 4096.0));
    let rest = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    Layout::new(50.0, &[place, place, place, turn, turn, turn, size, size, size], 0, &rest)
}

/// An object: its values, its speed and where it was published.
type Object = ([f64; 9], [f64; 2], Option<Place>);

/// Objects anywhere in a square, each with a speed of its own.
fn spread(objects: usize, side: f64) -> Vec<Object> {
    let mut rng = Rng(7);
    (0..objects)
        .map(|_| {
            let mut at = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            at[0] = rng.unit() * side;
            at[2] = rng.unit() * side;
            let speed = [rng.unit() * 10.0 - 5.0, rng.unit() * 10.0 - 5.0];
            (at, speed, None)
        })
        .collect()
}

/// One tick of everything moving and turning.
fn walk(state: &mut [Object], side: f64) {
    for (at, speed, _) in state {
        for (axis, speed) in [0, 2].into_iter().zip(speed) {
            at[axis] += *speed / 30.0;
            if !(0.0..=side).contains(&at[axis]) {
                *speed = -*speed;
                at[axis] = at[axis].clamp(0.0, side);
            }
        }
        at[4] = (at[4] + 1.0) % 360.0;
    }
}

fn run(players: usize, objects: usize, in_sight: usize) {
    let side = (objects as f64 * std::f64::consts::PI * RADIUS * RADIUS / in_sight as f64).sqrt();
    let mut state = spread(objects, side);
    let layout = layout();
    let mut publisher = Publisher::new(&layout);
    let range = Range {
        enter: RADIUS,
        exit: RADIUS + 20.0,
        max_objects: usize::MAX,
    };
    let mut world = Fanout::new(&layout, range);
    let mut all: Vec<Player> = (0..players)
        .map(|i| Player {
            viewer: Viewer::new([0.0; 3], i as u32),
            rng: Rng(99 + i as u64 * 7919),
            number: 0,
            received: 0,
            acks: VecDeque::new(),
            bytes: 0,
            datagrams: 0,
        })
        .collect();
    let budget = Budget {
        bytes_per_s: 64 * 1024,
        burst: 16 * 1024,
        datagram: 1150,
        overhead: 33,
    };
    // What the first player is sent, for the client's side.
    let mut heard: Vec<Vec<u8>> = Vec::new();
    let mut times = [0.0; 5];
    for tick in 1..=WARM + TICKS {
        if tick == WARM {
            times = [0.0; 5];
            for player in &mut all {
                (player.bytes, player.datagrams) = (0, 0);
            }
        }
        walk(&mut state, side);
        let mut since = Instant::now();
        let mut lap = |part: &mut f64| {
            *part += since.elapsed().as_secs_f64() * 1e3 / f64::from(TICKS);
            since = Instant::now();
        };
        for (id, (at, _, place)) in (1..).zip(&mut state) {
            publisher.set(NetId::new(0, id), place, State { numbers: at, bytes: &[] });
        }
        let frame = publisher.publish();
        lap(&mut times[0]);
        world.begin(tick, [frame], [], []);
        lap(&mut times[1]);
        all.par_iter_mut()
            .zip(&state)
            .for_each(|(player, (at, ..))| {
                if player.acks.len() >= 3 {
                    if let Some(ack) = player.acks.pop_front() {
                        player.viewer.acknowledge(ack, tick);
                    }
                }
                player.viewer.look_from([at[0], at[1], at[2]]);
                player.viewer.select(&world);
            });
        lap(&mut times[2]);
        world.encode_parts(rayon::current_num_threads()).into_par_iter().for_each(EncodePart::run);
        lap(&mut times[3]);
        let first = std::sync::Mutex::new(&mut heard);
        all.par_iter_mut().enumerate().for_each(|(index, player)| {
            let now = u64::from(tick) * 33_333;
            let (rng, number, received) =
                (&mut player.rng, &mut player.number, &mut player.received);
            let (bytes, datagrams) = (&mut player.bytes, &mut player.datagrams);
            player
                .viewer
                .pack(&world, &budget, usize::MAX, now, |parcel| {
                    let Parcel::Datagram(datagram) = parcel else {
                        return;
                    };
                    *number += 1;
                    let arrives = rng.unit() >= 0.05;
                    if index == 0 && arrives {
                        first.lock().expect("one player").push(datagram.to_vec());
                    }
                    *received = *received << 1 | u64::from(arrives);
                    *bytes += datagram.len() + budget.overhead;
                    *datagrams += 1;
                });
            player.acks.push_back(Ack {
                newest: player.number,
                received: player.received,
            });
        });
        lap(&mut times[4]);
    }
    let sent = |of: fn(&Player) -> usize| {
        all.iter().map(of).sum::<usize>() as f64 / players as f64 / f64::from(TICKS)
    };
    let known: usize = all.iter().map(|p| p.viewer.objects()).sum();
    println!(
        "{players:5} players {objects:6} objects | publish {:5.2} begin {:5.2} select {:5.2} encode {:5.2} pack {:5.2} = {:6.2} ms | {:5.0} B {:4.2} datagrams per player and send, {:4.0} objects known | {:5} segments",
        times[0],
        times[1],
        times[2],
        times[3],
        times[4],
        times.iter().sum::<f64>(),
        sent(|p| p.bytes),
        sent(|p| p.datagrams),
        known as f64 / players as f64,
        world.segments(),
    );
    let mut mirror = Mirror::new(&layout);
    let (mut objects, since) = (0u64, Instant::now());
    for datagram in &heard {
        let _ = mirror.read(datagram, |_| objects += 1, |_| {});
    }
    let took = since.elapsed().as_secs_f64();
    println!(
        "      the client reads {:.0} datagrams a second, {:.0} million object states",
        heard.len() as f64 / took,
        objects as f64 / took / 1e6
    );
}

fn main() {
    let given: Vec<usize> = std::env::args().filter_map(|v| v.parse().ok()).collect();
    if let [players, objects, in_sight] = given[..] {
        return run(players, objects, in_sight);
    }
    println!("{} threads", rayon::current_num_threads());
    for (players, objects, in_sight) in [
        (100, 1_000, 100),
        (100, 10_000, 100),
        (1_000, 10_000, 100),
        (5_000, 50_000, 100),
        (500, 500, 500),
        (1_000, 1_000, 1_000),
    ] {
        run(players, objects, in_sight);
    }
}
