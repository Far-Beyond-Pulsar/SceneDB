//! The frames, and carrying something that moves from one to the others.
//!
//! What a frame could show is within a sphere around its content, its *reach*. A parent finds the children whose
//! reach something touches by hash, so the others cost nothing. Going down from a frame starts from the place in
//! that frame, never from the root: numbers are only as large as the nearest common parent needs.

use ahash::AHashMap;

use super::space::{
    centre, checked, contains, down, grown, half_diagonal, length, place_up, sub, touches, union,
    up, V3,
};
use super::tiles::{Level, NONE};
use super::{Box3, FrameError, FrameKey, Pose};

/// The chunks of a frame that are of one channel.
pub(super) struct Layer {
    pub channel: u8,
    pub levels: Vec<Level>,
}

/// A sphere: the centre in the frame itself and in its parent, and the radius.
#[derive(Clone, Copy)]
struct Reach {
    centre: V3,
    in_parent: V3,
    radius: f64,
}

pub(super) struct Frame {
    pub key: FrameKey,
    pub parent: u32,
    pub pose: Pose,
    /// It was removed, and goes with its last chunk.
    pub dying: bool,
    pub layers: Vec<Layer>,
    pub chunks: u32,
    pub solids: u32,
    /// A move shorter than this changes nothing here.
    pub notice: f64,
    /// How far from its content something may be and still matter here.
    pub longest: f64,
    /// Around the bounds of its chunks. It only grows.
    pub content: Option<Box3>,
    /// Around the reaches of its children, with room for them to move.
    below: Option<Box3>,
    children: Vec<u32>,
    near: Near,
    reach: Option<Reach>,
    /// Where it is in its parent's [`Near`], and the next one there.
    slot: Option<(i32, [i64; 3])>,
    next: u32,
}

/// The children of a frame by place, each in a grid whose cells its reach fits into.
#[derive(Default)]
struct Near {
    grids: Vec<(i32, AHashMap<[i64; 3], u32>)>,
    /// No child moves faster than this.
    fastest: f64,
}

#[derive(Default)]
pub(super) struct Frames {
    pub list: Vec<Frame>,
    free: Vec<u32>,
    index: AHashMap<FrameKey, u32>,
    /// The largest scale of a source's ranges.
    pub scale: f64,
    /// Rises when anything moved or what can be reached changed.
    pub version: u64,
}

impl Frames {
    pub fn find(&self, key: FrameKey) -> Option<u32> {
        self.index.get(&key).copied()
    }

    /// One that was not removed.
    pub fn find_live(&self, key: FrameKey) -> Option<u32> {
        self.find(key)
            .filter(|&frame| !self.list[frame as usize].dying)
    }

    /// The frame, made as a root at rest if it is not there.
    pub fn find_or_add(&mut self, key: FrameKey) -> u32 {
        if let Some(frame) = self.find(key) {
            self.list[frame as usize].dying = false;
            return frame;
        }
        let frame = Frame {
            key,
            parent: NONE,
            pose: Pose::default(),
            dying: false,
            layers: Vec::new(),
            chunks: 0,
            solids: 0,
            notice: 0.0,
            longest: 0.0,
            content: None,
            below: None,
            children: Vec::new(),
            near: Near::default(),
            reach: None,
            slot: None,
            next: NONE,
        };
        let at = match self.free.pop() {
            Some(free) => {
                self.list[free as usize] = frame;
                free
            }
            None => {
                self.list.push(frame);
                self.list.len() as u32 - 1
            }
        };
        self.index.insert(key, at);
        self.version += 1;
        at
    }

    pub fn set(
        &mut self,
        key: FrameKey,
        parent: Option<FrameKey>,
        pose: Pose,
    ) -> Result<(), FrameError> {
        let pose = checked(pose).ok_or(FrameError::NotFinite)?;
        let to = match parent {
            Some(parent) => self
                .find_live(parent)
                .ok_or(FrameError::UnknownParent(parent))?,
            None => NONE,
        };
        let mut above = to;
        while above != NONE {
            if self.list[above as usize].key == key {
                return Err(FrameError::Cycle);
            }
            above = self.list[above as usize].parent;
        }
        let frame = self.find_or_add(key);
        let of = &mut self.list[frame as usize];
        if of.parent == to && of.pose == pose {
            return Ok(());
        }
        of.pose = pose;
        if of.parent != to {
            self.unhook(frame);
            self.list[frame as usize].parent = to;
            if to != NONE {
                self.list[to as usize].children.push(frame);
            }
            self.fit(frame);
        }
        self.place(frame);
        self.version += 1;
        Ok(())
    }

    /// Mark a frame and all below it as removed, and give them.
    pub fn remove(&mut self, frame: u32) -> Vec<u32> {
        self.unhook(frame);
        let mut all = vec![frame];
        let mut done = 0;
        while done < all.len() {
            let of = &mut self.list[all[done] as usize];
            of.dying = true;
            of.parent = NONE;
            of.slot = None;
            of.next = NONE;
            of.near = Near::default();
            of.below = None;
            all.append(&mut of.children);
            done += 1;
        }
        self.version += 1;
        all
    }

    /// The last chunk of a removed frame is gone.
    pub fn forget(&mut self, frame: u32) {
        let of = &mut self.list[frame as usize];
        self.index.remove(&of.key);
        of.layers.clear();
        // It may be named twice as gone. Forgotten twice, two frames would get its place.
        of.dying = false;
        self.free.push(frame);
    }

    /// Out of its parent.
    fn unhook(&mut self, frame: u32) {
        self.unplace(frame);
        let parent = self.list[frame as usize].parent;
        if parent != NONE {
            self.list[parent as usize]
                .children
                .retain(|&child| child != frame);
        }
        self.list[frame as usize].parent = NONE;
    }

    /// Its content, its ranges or its children changed: work out its reach again.
    pub fn fit(&mut self, frame: u32) {
        let of = &self.list[frame as usize];
        if of.parent == NONE {
            // Nothing looks for it from above.
            return;
        }
        // A frame that just got a parent did not follow its children before.
        let mut below = of.below;
        for &child in &of.children {
            if let Some(ball) = self.list[child as usize].ball() {
                below = Some(below.map_or(ball, |below| union(&below, &ball)));
            }
        }
        let of = &mut self.list[frame as usize];
        of.below = below;
        let own = of
            .content
            .map(|content| grown(&content, of.longest * self.scale.max(1.0)));
        let all = match (own, below) {
            (Some(own), Some(below)) => Some(union(&own, &below)),
            (own, below) => own.or(below),
        };
        of.reach = all.map(|all| Reach {
            centre: centre(&all),
            in_parent: [0.0; 3],
            radius: half_diagonal(&all),
        });
        self.place(frame);
    }

    /// The ranges of every frame changed.
    pub fn fit_all(&mut self) {
        for frame in 0..self.list.len() as u32 {
            if !self.list[frame as usize].dying {
                self.fit(frame);
            }
        }
        self.version += 1;
    }

    /// Put it where its pose says, in its parent's table.
    fn place(&mut self, frame: u32) {
        let of = &mut self.list[frame as usize];
        let parent = of.parent;
        let Some(reach) = &mut of.reach else {
            return self.unplace(frame);
        };
        if parent == NONE {
            return;
        }
        reach.in_parent = place_up(&of.pose, reach.centre);
        let speed = length(of.pose.velocity) + length(of.pose.spin) * length(reach.centre);
        // At least a metre: a cell of nothing would have no place.
        let size = (reach.radius * 2.0).max(1.0).log2().ceil() as i32;
        let side = f64::from(size).exp2();
        let slot = (size, reach.in_parent.map(|n| (n / side).floor() as i64));
        if of.slot != Some(slot) {
            self.unplace(frame);
            let near = &mut self.list[parent as usize].near;
            let grid = match near.grids.iter().position(|(of, _)| *of == size) {
                Some(grid) => grid,
                None => {
                    near.grids.push((size, AHashMap::new()));
                    near.grids.len() - 1
                }
            };
            let before = near.grids[grid].1.insert(slot.1, frame).unwrap_or(NONE);
            let of = &mut self.list[frame as usize];
            of.next = before;
            of.slot = Some(slot);
        }
        let ball = self.list[frame as usize].ball();
        let above = &mut self.list[parent as usize];
        above.near.fastest = above.near.fastest.max(speed);
        let Some(ball) = ball.filter(|_| above.parent != NONE) else {
            return;
        };
        if above.below.is_some_and(|below| contains(&below, &ball)) {
            return;
        }
        // Room to move, so that what goes round or away does not come here every time.
        let below = above.below.map_or(ball, |below| union(&below, &ball));
        above.below = Some(grown(&below, half_diagonal(&below) * 0.25));
        self.fit(parent);
    }

    fn unplace(&mut self, frame: u32) {
        let of = &mut self.list[frame as usize];
        let (parent, next) = (of.parent, of.next);
        let Some((size, cell)) = of.slot.take() else {
            return;
        };
        of.next = NONE;
        if parent == NONE {
            return;
        }
        let near = &mut self.list[parent as usize].near;
        let Some((_, grid)) = near.grids.iter_mut().find(|(of, _)| *of == size) else {
            return;
        };
        let Some(first) = grid.get_mut(&cell) else {
            return;
        };
        if *first == frame {
            if next == NONE {
                grid.remove(&cell);
            } else {
                *first = next;
            }
            return;
        }
        let mut before = *first;
        while self.list[before as usize].next != frame {
            before = self.list[before as usize].next;
        }
        self.list[before as usize].next = next;
    }

    /// Carry something that moves in `frame` into every frame that has chunks it could reach within `seconds`,
    /// `margin` around it: `each(frame, at, velocity)`. It ends when `each` says `false`, and says so.
    pub fn carry(
        &self,
        frame: u32,
        (mut at, mut velocity): (V3, V3),
        seconds: f64,
        margin: f64,
        each: &mut dyn FnMut(u32, V3, V3) -> bool,
    ) -> bool {
        let (mut frame, mut from) = (frame, NONE);
        loop {
            if !self.spread(frame, from, (at, velocity), seconds, margin, each) {
                return false;
            }
            let of = &self.list[frame as usize];
            if of.parent == NONE {
                return true;
            }
            (at, velocity) = up(&of.pose, at, velocity);
            (from, frame) = (frame, of.parent);
        }
    }

    /// Whether something at `at` could reach a chunk of `of` itself, `more` further than ranges go.
    fn is_near(&self, of: &Frame, at: V3, more: f64) -> bool {
        let reach = of.longest * self.scale.max(1.0) + more;
        of.content
            .is_some_and(|content| touches(&grown(&content, reach), &Box3 { min: at, max: at }))
    }

    /// This frame and those below it, but `from`.
    fn spread(
        &self,
        frame: u32,
        from: u32,
        (at, velocity): (V3, V3),
        seconds: f64,
        margin: f64,
        each: &mut dyn FnMut(u32, V3, V3) -> bool,
    ) -> bool {
        let of = &self.list[frame as usize];
        let far = length(velocity) * seconds + margin;
        // What passes a frame far from its chunks sees none of them, however fast it goes by.
        if of.chunks > 0 && !of.dying && self.is_near(of, at, far) && !each(frame, at, velocity) {
            return false;
        }
        if of.near.grids.is_empty() {
            return true;
        }
        let more = far + of.near.fastest * seconds;
        for (size, grid) in &of.near.grids {
            let side = f64::from(*size).exp2();
            // A reach sticks out of its cell by half a side at most.
            let around = more + side * 0.501;
            let first = at.map(|n| ((n - around) / side).floor());
            let last = at.map(|n| ((n + around) / side).floor());
            let many = (0..3).map(|i| last[i] - first[i] + 1.0).product::<f64>();
            let mut look = |mut child: u32| {
                while child != NONE {
                    let below = &self.list[child as usize];
                    let reach = below.reach.filter(|_| child != from);
                    if reach.is_some_and(|reach| {
                        length(sub(at, reach.in_parent)) <= reach.radius + more
                    }) {
                        let moved = down(&below.pose, at, velocity);
                        if !self.spread(child, NONE, moved, seconds, margin, each) {
                            return false;
                        }
                    }
                    child = below.next;
                }
                true
            };
            if many > grid.len() as f64 {
                if !grid.values().all(|&child| look(child)) {
                    return false;
                }
                continue;
            }
            let [x, y, z] = [0, 1, 2].map(|i| first[i] as i64..=last[i] as i64);
            for z in z {
                for y in y.clone() {
                    for x in x.clone() {
                        if grid.get(&[x, y, z]).is_some_and(|&child| !look(child)) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

impl Frame {
    /// Around its reach, in its parent, however it turns.
    fn ball(&self) -> Option<Box3> {
        let reach = self.reach?;
        let at = place_up(&self.pose, reach.centre);
        Some(grown(&Box3 { min: at, max: at }, reach.radius))
    }

    pub fn level(&self, channel: u8, size: i8) -> Option<&Level> {
        let layer = self.layers.iter().find(|layer| layer.channel == channel)?;
        layer.levels.iter().find(|level| level.size == size)
    }

    pub fn level_mut(&mut self, channel: u8, size: i8) -> &mut Level {
        let layer = match self
            .layers
            .iter()
            .position(|layer| layer.channel == channel)
        {
            Some(layer) => layer,
            None => {
                self.layers.push(Layer {
                    channel,
                    levels: Vec::new(),
                });
                self.layers.len() - 1
            }
        };
        let levels = &mut self.layers[layer].levels;
        let level = match levels.iter().position(|level| level.size == size) {
            Some(level) => level,
            None => {
                levels.push(Level::new(size));
                levels.len() - 1
            }
        };
        &mut levels[level]
    }
}
