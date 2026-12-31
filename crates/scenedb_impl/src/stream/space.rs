//! Vectors, boxes, and how near a straight path comes to a box.

use super::{Box3, Pose};

pub(super) type V3 = [f64; 3];

pub(super) const ZERO: V3 = [0.0; 3];

pub(super) fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(super) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn is_finite(numbers: &[f64]) -> bool {
    numbers.iter().all(|n| n.is_finite())
}

fn rotate([x, y, z, w]: [f64; 4], v: V3) -> V3 {
    let axis = [x, y, z];
    let t = cross(axis, v).map(|n| 2.0 * n);
    add(add(v, t.map(|n| w * n)), cross(axis, t))
}

/// The pose with a rotation of length one; `None` when that cannot be.
pub(super) fn checked(mut pose: Pose) -> Option<Pose> {
    let size = pose.rotation.iter().map(|n| n * n).sum::<f64>().sqrt();
    let numbers = [pose.position, pose.velocity, pose.spin];
    if !size.is_finite() || size < 1e-6 || !numbers.iter().all(|v| is_finite(v)) {
        return None;
    }
    pose.rotation = pose.rotation.map(|n| n / size);
    Some(pose)
}

/// A place in the frame of `pose`, in its parent.
pub(super) fn place_up(pose: &Pose, at: V3) -> V3 {
    add(pose.position, rotate(pose.rotation, at))
}

/// Something that moves in the frame of `pose`, in its parent.
pub(super) fn up(pose: &Pose, at: V3, velocity: V3) -> (V3, V3) {
    let from_origin = rotate(pose.rotation, at);
    let carried = add(pose.velocity, cross(pose.spin, from_origin));
    (
        add(pose.position, from_origin),
        add(carried, rotate(pose.rotation, velocity)),
    )
}

/// Something that moves in the parent, in the frame of `pose`.
pub(super) fn down(pose: &Pose, at: V3, velocity: V3) -> (V3, V3) {
    let [x, y, z, w] = pose.rotation;
    let back = [-x, -y, -z, w];
    let from_origin = sub(at, pose.position);
    let carried = add(pose.velocity, cross(pose.spin, from_origin));
    (
        rotate(back, from_origin),
        rotate(back, sub(velocity, carried)),
    )
}

pub(super) fn is_box(b: &Box3) -> bool {
    is_finite(&b.min) && is_finite(&b.max) && (0..3).all(|i| b.min[i] <= b.max[i])
}

pub(super) fn union(a: &Box3, b: &Box3) -> Box3 {
    Box3 {
        min: [0, 1, 2].map(|i| a.min[i].min(b.min[i])),
        max: [0, 1, 2].map(|i| a.max[i].max(b.max[i])),
    }
}

pub(super) fn grown(b: &Box3, by: f64) -> Box3 {
    Box3 {
        min: b.min.map(|n| n - by),
        max: b.max.map(|n| n + by),
    }
}

pub(super) fn contains(outer: &Box3, inner: &Box3) -> bool {
    (0..3).all(|i| outer.min[i] <= inner.min[i] && inner.max[i] <= outer.max[i])
}

pub(super) fn touches(a: &Box3, b: &Box3) -> bool {
    (0..3).all(|i| a.min[i] <= b.max[i] && b.min[i] <= a.max[i])
}

pub(super) fn centre(b: &Box3) -> V3 {
    // Halved first: the sum of two large numbers could be infinite.
    [0, 1, 2].map(|i| b.min[i] * 0.5 + b.max[i] * 0.5)
}

pub(super) fn half_diagonal(b: &Box3) -> f64 {
    length(sub(b.max, b.min)) * 0.5
}

/// A straight way: from `at` with `velocity`, for `seconds`.
#[derive(Clone, Copy)]
pub(super) struct Path {
    pub at: V3,
    pub velocity: V3,
    pub seconds: f64,
}

impl Path {
    /// Cut to `longest`.
    pub fn new(at: V3, velocity: V3, seconds: f64, longest: f64) -> Self {
        let speed = length(velocity);
        let seconds = if speed * seconds > longest {
            longest / speed
        } else {
            seconds
        };
        Path {
            at,
            velocity,
            seconds,
        }
    }

    fn end(&self) -> V3 {
        [0, 1, 2].map(|i| self.at[i] + self.velocity[i] * self.seconds)
    }

    pub fn bounds(&self) -> Box3 {
        let end = self.end();
        Box3 {
            min: [0, 1, 2].map(|i| self.at[i].min(end[i])),
            max: [0, 1, 2].map(|i| self.at[i].max(end[i])),
        }
    }

    /// How near it comes to `b`.
    pub fn distance(&self, b: &Box3) -> f64 {
        // How far a place is outside the box, along each axis.
        let outside = |t: f64| {
            [0, 1, 2].map(|i| {
                let at = self.at[i] + self.velocity[i] * t;
                (at - b.max[i]).max(0.0) + (at - b.min[i]).min(0.0)
            })
        };
        // Half the slope of the squared distance over time. It never falls, and is straight between the times
        // the path crosses a side of the box.
        let slope = |t: f64| dot(outside(t), self.velocity);
        let (mut from, mut to) = (0.0, self.seconds);
        if slope(from) >= 0.0 {
            return length(outside(from));
        }
        if slope(to) <= 0.0 {
            return length(outside(to));
        }
        for i in 0..3 {
            for side in [b.min[i], b.max[i]] {
                let t = (side - self.at[i]) / self.velocity[i];
                if t > from && t < to {
                    if slope(t) < 0.0 {
                        from = t;
                    } else {
                        to = t;
                    }
                }
            }
        }
        let (falling, rising) = (-slope(from), slope(to));
        let share = if falling + rising > 0.0 {
            falling / (falling + rising)
        } else {
            0.0
        };
        length(outside(from + (to - from) * share))
    }

    /// Whether it comes within `margin` of `b` along every axis in the first `seconds`.
    pub fn passes(&self, seconds: f64, margin: f64, b: &Box3) -> bool {
        let (mut enters, mut leaves) = (0.0_f64, seconds);
        for i in 0..3 {
            let low = b.min[i] - margin - self.at[i];
            let high = b.max[i] + margin - self.at[i];
            let speed = self.velocity[i];
            if speed == 0.0 {
                if low > 0.0 || high < 0.0 {
                    return false;
                }
                continue;
            }
            let (a, b) = (low / speed, high / speed);
            enters = enters.max(a.min(b));
            leaves = leaves.min(a.max(b));
        }
        enters <= leaves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn a_path_comes_as_near_as_its_nearest_place() {
        let mut rng = StdRng::seed_from_u64(11);
        for round in 0..2_000 {
            let mut v = |by: f64| [0; 3].map(|_| rng.gen_range(-by..by));
            let (a, b) = (v(50.0), v(50.0));
            let cube = Box3 {
                min: [0, 1, 2].map(|i| a[i].min(b[i])),
                max: [0, 1, 2].map(|i| a[i].max(b[i])),
            };
            let mut velocity = v(40.0);
            if round % 5 == 0 {
                velocity[round % 3] = 0.0;
            }
            let path = Path {
                at: v(150.0),
                velocity,
                seconds: 4.0,
            };
            let still = |t: f64| Path {
                at: [0, 1, 2].map(|i| path.at[i] + velocity[i] * t),
                velocity: ZERO,
                seconds: 0.0,
            };
            let steps = 4_000;
            let nearest = (0..=steps)
                .map(|n| still(4.0 * f64::from(n) / f64::from(steps)).distance(&cube))
                .fold(f64::INFINITY, f64::min);
            let found = path.distance(&cube);
            assert!(
                found <= nearest + 1e-9 && found >= nearest - 0.05,
                "{found} {nearest}"
            );
        }
    }

    #[test]
    fn down_undoes_up() {
        let pose = checked(Pose {
            position: [1e6, -3.0, 20.0],
            rotation: [0.3, -0.5, 0.1, 0.9],
            velocity: [5.0, 6.0, 7.0],
            spin: [0.1, 0.2, -0.3],
        })
        .unwrap();
        let (at, velocity) = ([10.0, 20.0, 30.0], [-1.0, 2.0, 0.5]);
        let (up_at, up_velocity) = up(&pose, at, velocity);
        let (back, back_velocity) = down(&pose, up_at, up_velocity);
        assert!(length(sub(back, at)) < 1e-8 && length(sub(back_velocity, velocity)) < 1e-8);
        // What stands on the frame moves as the frame does.
        let later = |t: f64| {
            let spun = add(up_at, up(&pose, at, ZERO).1.map(|n| n * t));
            length(sub(spun, up_at))
        };
        assert!(later(1.0) > 1.0);
    }
}
