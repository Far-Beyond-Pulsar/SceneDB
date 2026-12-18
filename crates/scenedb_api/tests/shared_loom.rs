//! Model check (loom) of the seqlock protocol in `shared.rs`: the same
//! compare-exchange / fence / relaxed-word / release-store sequence on loom's
//! atomics, exhaustively over the interleavings of a small configuration.
//! The production code uses `AtomicU32::from_ptr` on column memory, which loom
//! cannot instrument, so this checks the protocol, not the pointer plumbing
//! (the stress tests cover that).

use loom::sync::atomic::{fence, AtomicU32, Ordering};
use loom::sync::Arc;
use loom::thread;

struct Row {
    seq: AtomicU32,
    a: AtomicU32,
    b: AtomicU32,
}

fn write(r: &Row, v: u32) {
    let s = loop {
        let s = r.seq.load(Ordering::Relaxed);
        if s & 1 == 0 && r.seq.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            break s;
        }
        thread::yield_now();
    };
    fence(Ordering::Release);
    r.a.store(v, Ordering::Relaxed);
    r.b.store(v, Ordering::Relaxed);
    r.seq.store(s + 2, Ordering::Release);
}

fn read(r: &Row) -> (u32, u32) {
    loop {
        let s1 = r.seq.load(Ordering::Acquire);
        if s1 & 1 == 0 {
            let a = r.a.load(Ordering::Relaxed);
            let b = r.b.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            if r.seq.load(Ordering::Relaxed) == s1 {
                return (a, b);
            }
        }
        thread::yield_now();
    }
}

fn bounded() -> loom::model::Builder {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b
}

fn row() -> Arc<Row> {
    Arc::new(Row { seq: AtomicU32::new(0), a: AtomicU32::new(0), b: AtomicU32::new(0) })
}

/// One writer overwriting twice, one reader: the reader sees a whole pair, always.
#[test]
fn a_reader_never_sees_a_torn_pair() {
    bounded().check(|| {
        let r = row();
        let w = { let r = r.clone(); thread::spawn(move || { write(&r, 1); write(&r, 2); }) };
        let rd = { let r = r.clone(); thread::spawn(move || { let (a, b) = read(&r); assert_eq!(a, b, "torn"); assert!(a <= 2); }) };
        w.join().unwrap();
        rd.join().unwrap();
        assert_eq!(read(&r), (2, 2));
    });
}

/// Two writers: the stripe lock serialises them, so the row ends as one of
/// their values with both words equal, and a final read agrees.
#[test]
fn two_writers_are_serialised() {
    bounded().check(|| {
        let r = row();
        let w1 = { let r = r.clone(); thread::spawn(move || write(&r, 1)) };
        let w2 = { let r = r.clone(); thread::spawn(move || write(&r, 2)) };
        w1.join().unwrap();
        w2.join().unwrap();
        let (a, b) = read(&r);
        assert_eq!(a, b);
        assert!(a == 1 || a == 2);
        assert_eq!(r.seq.load(Ordering::Relaxed), 4, "two completed writes advance the sequence by 4");
    });
}

/// The coalesced dirty bit: a writer stores the value, fences and tests the bit; a consumer takes the bit,
/// fences and reads the value. Whatever the order, the consumer sees the new value or a mark is left for it.
#[test]
fn a_write_is_seen_by_the_drain_or_leaves_its_mark() {
    bounded().check(|| {
        // The bit starts set: an earlier write is waiting to be drained.
        let value = Arc::new(AtomicU32::new(0));
        let bit = Arc::new(AtomicU32::new(1));
        let w = {
            let (value, bit) = (value.clone(), bit.clone());
            thread::spawn(move || {
                value.store(1, Ordering::Release);
                fence(Ordering::SeqCst);
                if bit.load(Ordering::Acquire) == 0 {
                    bit.fetch_or(1, Ordering::SeqCst);
                }
            })
        };
        let taken = bit.swap(0, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let seen = if taken == 1 { value.load(Ordering::Acquire) } else { 0 };
        w.join().unwrap();
        assert!(seen == 1 || bit.load(Ordering::SeqCst) == 1, "the write was lost");
    });
}
